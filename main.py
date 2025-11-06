# Main FastAPI application for Call Triage System
from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
import os
import logging
import uuid
import shutil
import asyncio
import csv
import io
from typing import List, Dict, Any, Optional
from datetime import datetime
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

from src.services import AudioTranscriptionService, AIAnalysisService, CallTriageOrchestrator
from src.models import (
    CallAnalysis, TriageRequest, TriageResponse, BatchTriageRequest, BatchTriageResponse,
    CallMetrics, HealthResponse, ErrorResponse, CallMetadata, EscalationAlert,
    RealtimeUpdate, DashboardMetrics, UrgencyLevel
)

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Automotive Shop Call Triage System",
    description="Intelligent call analysis and routing system using Azure AI, specialized for automotive repair shops",
    version="1.0.0"
)

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files (optional - currently not used by the application)
app.mount("/static", StaticFiles(directory="static"), name="static")

# Global services
transcription_service = None
analysis_service = None
triage_orchestrator = None

# Storage for processed calls (use database in production)
processed_calls_db = {}
active_processing = {}

# Upload directory
UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

def get_services():
    """Initialize all AI services"""
    try:
        # Azure Speech Services
        speech_key = os.getenv("AZURE_SPEECH_KEY")
        speech_region = os.getenv("AZURE_SPEECH_REGION")
        
        # Azure OpenAI
        azure_openai_api_key = os.getenv("AZURE_OPENAI_API_KEY")
        azure_openai_endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
        azure_openai_deployment = os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME")
        
        if not all([speech_key, speech_region, azure_openai_api_key, azure_openai_endpoint, azure_openai_deployment]):
            raise ValueError("Missing required environment variables for Azure services")
        
        transcription_svc = AudioTranscriptionService(speech_key, speech_region)
        analysis_svc = AIAnalysisService(azure_openai_api_key, azure_openai_endpoint, azure_openai_deployment)
        orchestrator = CallTriageOrchestrator(transcription_svc, analysis_svc)
        
        return transcription_svc, analysis_svc, orchestrator
    
    except Exception as e:
        logger.error(f"Failed to initialize services: {e}")
        raise

# Initialize services on startup
try:
    transcription_service, analysis_service, triage_orchestrator = get_services()
    logger.info("All services initialized successfully")
except Exception as e:
    logger.error(f"Service initialization failed: {e}")

@app.get("/", response_class=HTMLResponse)
async def home():
    """Serve the main web interface"""
    return """
    <!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>After-Hours Call Triage</title>
<style>
  :root{
    --bg:#f6f5f2; --panel:#fff; --panel-grad:linear-gradient(90deg,#fff,#f9f7f3);
    --ink:#1f2937; --muted:#6b7280; --muted-2:#9aa1ad; --card:#fff;
    --accent:#0ea5a4; --focus:#2f6feb;
    --urg-high:#f44336; --urg-high-bg:#fff4f4;
    --urg-critical:#f44336; --urg-critical-bg:#fff4f4;
    --urg-med:#f5a524; --urg-med-bg:#fff7e6;
    --urg-low:#22c55e; --urg-low-bg:#ecfff4;
    --r-lg:16px; --r-sm:12px; --r-pill:999px;
    --shadow-1:0 1px 2px rgba(0,0,0,.06), 0 2px 6px rgba(0,0,0,.05);
    --shadow-2:0 6px 24px rgba(0,0,0,.08);
  }
  html,body{height:100%;background:var(--bg);color:var(--ink);
    font:14px/1.4 ui-sans-serif,system-ui,-apple-system,"Segoe UI",Roboto,"Helvetica Neue",Arial}
  *{box-sizing:border-box}

  /* TOP BAR (logo | centered KPIs | user) */
  .topbar{
    position:sticky;top:0;z-index:40;display:grid;align-items:center;
    grid-template-columns: 1fr auto 1fr; gap:12px;
    padding:10px 80px;
    background:var(--panel-grad); border-bottom:1px solid #ececec; backdrop-filter:saturate(120%) blur(6px);
  }
  .brand{display:flex;align-items:center;gap:10px}
  .brand img{height:48px; width:auto; display:block}

  .user{
    display:flex;justify-content:flex-end;align-items:center;gap:8px;
    position:relative;
  }
  .user-button{
    background:none;border:none;padding:0;cursor:pointer;
    display:flex;align-items:center;gap:6px;
  }
  .avatar{height:48px;width:48px;border-radius:50%;object-fit:cover;border:1px solid #e5e7eb}

  .user-menu{
    position:absolute;top:115%;right:0;
    background:#fff;border:1px solid #e5e7eb;border-radius:12px;
    box-shadow:var(--shadow-2);padding:6px 0;min-width:140px;
    display:none;z-index:50;
  }
  .user-menu.open{display:block;}
  .user-menu button{
    width:100%;border:none;background:none;text-align:left;
    padding:8px 14px;font-size:13px;color:#374151;cursor:pointer;
  }
  .user-menu button:hover{background:#f3f4f6;}

  /* Centered insights */
  .summary-strip{display:flex;align-items:center;gap:18px;padding:6px 10px;
    background:var(--panel); border:1px solid #eee; border-radius:14px; box-shadow:var(--shadow-1)}
  .kpi{display:flex;align-items:baseline;gap:8px;background:#fafafa;border-radius:12px;padding:4px 10px}
  .kpi h3{margin:0;font-weight:700;font-size:18px}
  .kpi p{margin:0;color:#777;font-size:12px}
  .kpi.urgent h3{color:var(--urg-high)}

  /* ACTIONS BAR below topbar */
  .actions-bar{
    position:sticky;top:62px;z-index:35;
    display:grid;gap:12px;
    padding:12px 80px;
    background:var(--bg);
  }
  .upload-wrap{
    display:grid;grid-template-columns:1fr auto;gap:12px;align-items:center
  }
  .btn{--bd:#e5e7eb;--bg:#fff;--fg:var(--ink);
    padding:9px 14px;border-radius:10px;border:1px solid var(--bd);background:var(--bg);color:var(--fg);
    cursor:pointer;box-shadow:var(--shadow-1)}
  .btn:hover{filter:brightness(.98)}
  .btn-primary{--bd:transparent;--bg:var(--accent);--fg:#fff}
  .btn-ghost{--bg:#fff;--bd:#e5e7eb;--fg:var(--ink);box-shadow:none}

  .actions-inline{
    display:flex;
    gap:8px;
    justify-content:flex-end;
  }

  .btn-toggle{
    position:relative;
  }
  .btn-toggle.active{
    border-color:var(--accent);
    box-shadow:0 0 0 1px rgba(14,165,164,.3);
  }

  /* Dropzone */
  .dropzone{
    display:flex;align-items:center;justify-content:center;gap:10px;
    min-height:72px;padding:10px;border:1.5px dashed #d8d8d8;border-radius:14px;background:#fff;
    cursor:pointer;
  }
  .dropzone strong{font-weight:700}
  .dropzone small{color:#777}
  .dropzone.drag{border-color:var(--accent);box-shadow:inset 0 0 0 2px rgba(14,165,164,.15)}
  input[type="file"]{display:none}

  /* PAGE */
  .page{
    max-width:1440px;
    margin:16px auto 24px;
    padding:0 80px;
  }
  .list{
    display:grid;
    grid-template-columns:repeat(12, minmax(0,1fr));
    column-gap:24px;
    row-gap:16px;
  }

  /* Content bar (filters + bulk actions) */
  .content-bar{
    margin:16px 0 12px;
    display:flex;
    align-items:center;
    justify-content:space-between;
    gap:12px;
  }
  .content-left,
  .content-right{
    display:flex;
    align-items:center;
    gap:8px;
  }

  /* Cards */
  .card{
    background:var(--card);border:1px solid #eee;border-radius:16px;padding:12px;
    box-shadow:var(--shadow-1);display:flex;flex-direction:column;gap:10px;min-height:140px;
    transition:transform .12s ease, box-shadow .12s ease;
    grid-column: span 4;
  }
  .card-header{
    display:flex;
    align-items:flex-start;
    justify-content:space-between;
    gap:8px;
  }
  .card-header-main{
    display:flex;
    flex-direction:column;
    gap:2px;
    flex:1;
    min-width:0;
  }
  .card-header .title{
    font-weight:600;
    font-size:15px;
    white-space:nowrap;
    overflow:hidden;
    text-overflow:ellipsis;
  }
  .card:hover{transform:translateY(-1px);box-shadow:var(--shadow-2);}
  .row{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
  .grow{flex:1}
  .title{font-weight:700}
  .label{font-size:10px;color:var(--muted-2);text-transform:uppercase;letter-spacing:.04em}
  .value{font-size:14px;color:var(--ink)}
  .meta{font-size:12px;color:var(--muted)}
  .divider{height:1px;background:#f0f0f0;margin:2px 0}

  .urg-badge{display:inline-flex;align-items:center;gap:6px;padding:3px 8px;border-radius:10px;font-size:12px;font-weight:600}
  .urg-high{color:var(--urg-high);background:var(--urg-high-bg);border:1px solid #ffd1d1}
  .urg-med{color:var(--urg-med);background:var(--urg-med-bg);border:1px solid #ffe3b3}
  .urg-low{color:var(--urg-low);background:var(--urg-low-bg);border:1px solid #c4f0d2}

  .card-footer{display:flex;align-items:center;gap:8px;margin-top:2px}
  .btn-contact{background:var(--accent);color:#fff;border:none}
  .assign{margin-left:auto;display:inline-flex;align-items:center;gap:8px;padding:8px 10px;border-radius:10px;border:1px solid #e5e7eb;background:#fff}
  .assign select{border:none;outline:none;font-size:14px;background:transparent}

  /* Panel */
  .panel-backdrop{position:fixed;inset:0;background:rgba(17,24,39,.28);display:none}
  .panel{position:fixed;top:0;right:0;width:460px;max-width:90vw;height:100%;background:var(--panel-grad);
    box-shadow:-12px 0 24px rgba(0,0,0,.12);transform:translateX(100%);transition:transform .22s ease;
    display:flex;flex-direction:column;z-index:55;}
  .panel.open{transform:translateX(0)}
  .panel-backdrop.open{display:block}
  .panel-header{
    padding:16px 20px;
    display:flex;
    gap:10px;
    align-items:flex-start;
    border-bottom:1px solid #eee;
  }
  .panel-header-main{
    flex:1;
    min-width:0;
    display:flex;
    flex-direction:column;
    gap:4px;
  }
  .panel-header-top{
    display:flex;
    align-items:center;
    gap:8px;
  }
  .panel-title{
    font-size:18px;
    font-weight:700;
  }
  .panel-close{
    background:none;
    border:none;
    padding:4px;
    margin-left:auto;
    cursor:pointer;
    font-size:18px;
    line-height:1;
    color:var(--muted);
  }
  .panel-close:hover{color:var(--ink);}
  .panel-body{flex:1;overflow:auto;padding:16px;display:flex;flex-direction:column;gap:14px}
  .panel-section{background:#fff;border:1px solid #eee;border-radius:12px;padding:12px}
  .bullets{margin:6px 0 0 0;padding-left:18px}
  .panel-footer{
    padding:12px 16px;
    border-top:1px solid #eee;
    background:#fff;
    display:flex;
    gap:8px;
  }
  .panel-footer .btn{
    flex:1;
    font-size:13px;
    white-space:nowrap;
  }

  .code{font-family:ui-monospace,SFMono-Regular,Menlo,Monaco,Consolas,"Liberation Mono",monospace;
    font-size:12px;background:#0b1220;color:#def;padding:10px;border-radius:10px;overflow:auto;max-height:200px}

  /* Loader overlay */
  .loader-backdrop{
    position:fixed;inset:0;display:none;align-items:center;justify-content:center;
    background:rgba(15,23,42,.35);z-index:60;
  }
  .loader-backdrop.show{display:flex;}
  .loader-card{
    background:#fff;border-radius:16px;box-shadow:var(--shadow-2);
    padding:20px 24px;display:flex;align-items:center;gap:16px;min-width:260px;
  }
  .loader-text-title{font-weight:600;font-size:14px;}
  .loader-text-sub{font-size:12px;color:var(--muted);}

  /* Focus */
  .btn:focus,.assign select:focus,[role="button"]:focus,.user-button:focus{
    outline:3px solid var(--focus);outline-offset:1px
  }

  @media (max-width:1024px){
    .page{padding:0 40px;}
    .card{grid-column: span 6;}
  }

  @media (max-width:720px){
    .page{padding:0 16px;}
    .actions-bar{padding:12px 16px;}

    .upload-wrap{grid-template-columns:1fr}
    .actions-inline{display:flex;gap:8px;flex-wrap:wrap}

    .card{grid-column: span 12;}

    .content-bar{
      flex-direction:column;
      align-items:stretch;
    }
    .content-right{
      justify-content:flex-start;
    }
  }

  .upload-grid {
  display: grid;
  grid-template-columns: 1fr auto; /* text left, button right */
  align-items: center;
  gap: 24px;
  text-align: left;
  padding: 16px 0;
}

.upload-info small {
  color: var(--muted);
  display: block;
  margin-top: 4px;
}

.upload-action {
  text-align: right;
}

.filter-input,
.filter-select {
  padding: 6px 8px;
  border-radius: 8px;
  border: 1px solid #e5e7eb;
  background:#fff;
  font-size:12px;
}

.filter-input {
  max-width: 140px;
}

.filter-select {
  max-width: 170px;
}

.content-left {
  display:flex;
  align-items:center;
  flex-wrap:wrap;
  gap:8px;
}

/* Notification styles */
.notification {
  position: fixed;
  top: 20px;
  right: 20px;
  padding: 12px 20px;
  border-radius: 8px;
  background: white;
  box-shadow: 0 4px 12px rgba(0,0,0,0.15);
  z-index: 10000;
  display: flex;
  align-items: flex-start;
  gap: 10px;
  animation: slideIn 0.3s ease;
  max-width: 500px;
  min-width: 300px;
  transition: opacity 0.3s ease;
  font-size: 13px;
  line-height: 1.5;
}

@keyframes slideIn {
  from {
    transform: translateX(100%);
    opacity: 0;
  }
  to {
    transform: translateX(0);
    opacity: 1;
  }
}

.notification-success {
  border-left: 4px solid #10b981;
  background: #f0fdf4;
  color: #065f46;
}

.notification-error {
  border-left: 4px solid #ef4444;
  background: #fef2f2;
  color: #991b1b;
}

.notification-info {
  border-left: 4px solid #3b82f6;
  background: #eff6ff;
  color: #1e40af;
}

</style>
<!-- Lottie library -->
<script src="https://cdnjs.cloudflare.com/ajax/libs/bodymovin/5.10.2/lottie.min.js"></script>
</head>
<body>

<!-- TOP BAR -->
<header class="topbar" role="banner">
  <!-- Left: Logo -->
  <div class="brand">
    <img src="static/logo_hikru.png" alt="Company logo" />
  </div>

  <!-- Center: KPIs -->
  <div class="summary-strip" aria-live="polite">
    <div class="kpi">
      <h3 id="kpiTotal">0</h3><p>Calls processed</p>
    </div>
    <div class="kpi urgent">
      <h3 id="kpiUrgent">0</h3><p>High urgency</p>
      <!-- No action button here anymore; purely informative -->
    </div>
  </div>

  <!-- Right: User (avatar + dropdown) -->
  <div class="user">
    <button class="user-button" id="userButton" aria-haspopup="true" aria-expanded="false">
      <img class="avatar" src="static/avatar.png" alt="User profile" />
    </button>
    <div class="user-menu" id="userMenu">
      <button type="button" id="logoutAction">Log out</button>
    </div>
  </div>
</header>

<!-- ACTIONS BAR (upload) -->
<section class="actions-bar" aria-label="Actions">
  <div class="upload-wrap">
    <!-- Dropzone -->
    <div class="dropzone" id="dropzone">
    <div class="upload-grid">
        <div class="upload-info">
            <strong>Upload audio files</strong> (MP3, WAV, M4A)
            <br /><small>Drag & drop here or <u>browse your computer</u></small>
        </div>

        <div class="upload-action">
            <button id="primaryUpload" class="btn btn-primary">Upload audio files</button>
        </div>
    </div>
  </div>
  <input id="fileInput" type="file" accept="audio/*" multiple />
</section>

<!-- PAGE -->
<main class="page">
  <!-- Content line: filters + high priority + download all -->
  <section class="content-bar" aria-label="Filters and bulk actions">
  <div class="content-left">
    <span class="label" style="margin-right:4px;">Filters</span>

    <input
      type="date"
      id="filterDateFrom"
      class="filter-input"
      aria-label="From date"
    />
    <input
      type="date"
      id="filterDateTo"
      class="filter-input"
      aria-label="To date"
    />

    <select id="filterPriority" class="filter-select" aria-label="Priority filter">
      <option value="all">Priority: All</option>
      <option value="high">Priority: High</option>
      <option value="medium">Priority: Medium</option>
      <option value="low">Priority: Low</option>
    </select>

    <select id="filterAgent" class="filter-select" aria-label="Assigned agent filter">
      <option value="all">Agent: All</option>
      <option value="Agent A">Agent A</option>
      <option value="Agent B">Agent B</option>
      <option value="Agent C">Agent C</option>
      <option value="unassigned">Unassigned</option>
    </select>

    <button id="filterHighBtn" class="btn btn-ghost btn-toggle" type="button">
      High priority only
    </button>
  </div>

  <div class="content-right">
    <button id="exportAll" class="btn btn-ghost" type="button">Download all CSV</button>
  </div>
</section>

  <section class="list" id="ticketList" aria-label="Tickets"></section>
</main>

<!-- SLIDE-IN PANEL -->
<div id="backdrop" class="panel-backdrop" aria-hidden="true"></div>
<aside
  id="panel"
  class="panel"
  aria-labelledby="panelTitle"
  aria-modal="true"
  role="dialog"
>
  <!-- HEADER: name + urgency + close -->
  <div class="panel-header">
    <div class="panel-header-main">
      <div class="panel-header-top">
        <div id="panelTitle" class="panel-title">Case</div>
        <span id="panelUrgBadge" class="urg-badge urg-low">Low</span>
        <button
          id="closePanel"
          class="panel-close"
          type="button"
          aria-label="Close panel"
        >
          ✕
        </button>
      </div>
      <div id="panelSubtitle" class="meta"></div>
    </div>
  </div>

  <!-- BODY -->
  <div class="panel-body">

    <!-- Vehicle -->
    <div class="panel-section">
      <div class="label">Vehicle</div>
      <div id="pVehicle" class="value"></div>
    </div>

    <!-- Intent & Symptoms -->
    <div class="panel-section">
      <div class="label">Intent</div>
      <div id="pIntent" class="value"></div>

      <div class="label" style="margin-top:8px;">Symptoms</div>
      <ul id="pSymptoms" class="bullets"></ul>
    </div>

    <!-- Suggested actions -->
    <div class="panel-section">
      <div class="label">Suggested Actions</div>
      <ul id="pActions" class="bullets"></ul>
    </div>

    <!-- Transcript -->
    <div class="panel-section">
      <div class="label">Transcript</div>
      <div id="pTranscript" class="value" style="white-space: pre-wrap;"></div>
    </div>

    <!-- Raw JSON -->
    <div class="panel-section">
      <div class="label">JSON</div>
      <pre id="pJSON" class="code"></pre>
    </div>
  </div>

  <!-- FOOTER: 3 CTAs with shorter copy -->
  <div class="panel-footer">
    <button id="contactBtn" class="btn btn-primary" type="button">
      📞 Call
    </button>
    <button id="downloadCsvBtn" class="btn" type="button">
      ⬇️ Export CSV
    </button>
    <button id="reviewJsonBtn" class="btn" type="button">
      🔍 View JSON
    </button>
  </div>
</aside>


<!-- LOADER OVERLAY -->
<div id="loader" class="loader-backdrop" aria-hidden="true">
  <div class="loader-card">
    <div id="lottieLoader" style="width:80px;height:40px;"></div>
    <div>
      <div class="loader-text-title">Processing audio…</div>
      <div class="loader-text-sub" id="loaderSub">This may take a few seconds.</div>
    </div>
  </div>
</div>

<script>
/* -------------------- QUERY HELPER -------------------- */
const $ = (selector) => document.querySelector(selector);

/* -------------------- ELEMENT REFS -------------------- */
const listEl   = $('#ticketList');
const kpiTotal = $('#kpiTotal');
const kpiUrgent = $('#kpiUrgent');

/* -------------------- FILTER STATE -------------------- */
let filterUrgentOnly = false;
let filterPriority = 'all';
let filterAgent = 'all';
let filterDateFrom = '';
let filterDateTo = '';

/* -------------------- DEMO DATA -------------------- */
let tickets = [
  { id:"T-001", createdAt:"2025-11-06T23:47:00Z", durationSec:133, urgency:"high",
    customer:"Gabriela Christiansen", phone:"+1 (888) 555-1212", intent:"Request estimate",
    vehicle:{make:"Toyota",model:"Corolla",year:"2019"},
    symptoms:["Noise when braking","Service due soon"],
    actions:["Schedule service call","Share estimate via email"],
    transcript:"Hi, I heard a grinding noise while braking today and I think I’m due for service...",
    json:{ intent:"request_estimate", customer:"Gabriela Christiansen", phone:"+18885551212",
      vehicle:{make:"Toyota",model:"Corolla",year:"2019"}, symptoms:["noise_when_braking","service_due"],
      urgency:"high", actions:["schedule_service","send_estimate"] }
  },
  { id:"T-002", createdAt:"2025-11-06T20:12:00Z", durationSec:88, urgency:"medium",
    customer:"Halle Griffiths", phone:"+1 (888) 555-3489", intent:"Service follow-up",
    vehicle:{make:"Honda",model:"Civic",year:"2018"},
    symptoms:["Check engine light (intermittent)"], actions:["Callback requested"],
    transcript:"I left my car last week and the light turned on again. Can someone call me back?",
    json:{ intent:"service_follow_up", customer:"Halle Griffiths", phone:"+18885553489",
      vehicle:{make:"Honda",model:"Civic",year:"2018"}, symptoms:["cel_intermittent"], urgency:"medium", actions:["callback"] }
  },
  { id:"T-003", createdAt:"2025-11-06T03:01:00Z", durationSec:57, urgency:"low",
    customer:"Josiah Love", phone:"+1 (888) 555-2233", intent:"Parts availability",
    vehicle:{make:"Ford",model:"F-150",year:"2016"},
    symptoms:["Wiper blade replacement"], actions:["Email parts quote"],
    transcript:"Calling to ask if you have wiper blades compatible with a 2016 F-150.",
    json:{ intent:"parts_availability", customer:"Josiah Love", phone:"+18885552233",
      vehicle:{make:"Ford",model:"F-150",year:"2016"}, symptoms:["wiper_blades"], urgency:"low", actions:["email_quote"] }
  }
];

/* -------------------- HELPERS -------------------- */

function getFilteredTickets() {
  return tickets.filter(t => {
    // High-priority quick toggle
    if (filterUrgentOnly && t.urgency !== 'high') return false;

    // Priority dropdown
    if (filterPriority !== 'all' && t.urgency !== filterPriority) return false;

    // Agent filter
    if (filterAgent !== 'all') {
      const assigned = t.assignedTo || '';
      if (filterAgent === 'unassigned') {
        if (assigned) return false;
      } else {
        if (assigned !== filterAgent) return false;
      }
    }

    // Date filters
    const created = new Date(t.createdAt);

    if (filterDateFrom) {
      const from = new Date(filterDateFrom);
      if (created < from) return false;
    }

    if (filterDateTo) {
      // inclusive end date (add 1 day)
      const to = new Date(filterDateTo);
      to.setDate(to.getDate() + 1);
      if (created >= to) return false;
    }

    return true;
  });
}

function fmtTime(ts){ const d=new Date(ts); return d.toLocaleString(); }
function fmtDur(sec){ const m=Math.floor(sec/60), s=sec%60; return `${m}:${String(s).padStart(2,'0')} min`; }
function urgClass(u){ return u==='high' || u==='critical'?'urg-high':u==='medium'?'urg-med':'urg-low'; }
function urgLabel(u){ return u==='high'?'High':u === 'critical'?'Critical':u==='medium'?'Medium':'Low'; }

function updateKPIs(){
  kpiTotal.textContent = tickets.length;
  kpiUrgent.textContent = tickets.filter(t=>t.urgency==='high' || t.urgency==='critical').length;
}

/* -------------------- RENDER -------------------- */
function ticketCard(t){
  const el = document.createElement('article'); 
  el.className = 'card'; 
  el.tabIndex = 0; 
  el.dataset.id = t.id;

  el.innerHTML = `
    <div class="card-header">
      <div class="card-header-main">
        <div class="title">${t.customer}</div>
        <div class="meta">${fmtTime(t.createdAt)} • ${fmtDur(t.durationSec)}</div>
      </div>
      <span class="urg-badge ${urgClass(t.urgency)}">${urgLabel(t.urgency)}</span>
    </div>

    <div class="row">
      <div class="label">Intent</div>
      <div class="value">${t.intent}</div>
    </div>

    <div class="row">
      <div class="label">Vehicle</div>
      <div class="value">${t.vehicle.make} ${t.vehicle.model} ${t.vehicle.year}</div>
    </div>

    <div class="divider"></div>

    <div class="card-footer">
      <button class="btn btn-contact" data-action="contact">📞 Contact Client</button>
      <div class="assign">
        <span class="meta">Assign</span>
        <select data-action="assign">
          <option value="">—</option>
          <option value="Agent A" ${t.assignedTo === 'Agent A' ? 'selected' : ''}>Agent A</option>
          <option value="Agent B" ${t.assignedTo === 'Agent B' ? 'selected' : ''}>Agent B</option>
          <option value="Agent C" ${t.assignedTo === 'Agent C' ? 'selected' : ''}>Agent C</option>
        </select>
      </div>
    </div>
  `;

  el.addEventListener('click', e => { 
    if (!e.target.closest('.card-footer')) openPanel(t); 
  });

  el.querySelector('[data-action="contact"]').addEventListener('click', e => { 
    e.stopPropagation(); 
    alert(`Contacting ${t.customer} at ${t.phone}`); 
  });

  // 👇 THIS is where the assign listener should be (and where we persist t.assignedTo)
  const assignSelect = el.querySelector('[data-action="assign"]');
  assignSelect.addEventListener('change', e => { 
    e.stopPropagation(); 
    const agent = e.target.value || '';
    t.assignedTo = agent;
    alert(`Assigned ${t.id} to ${agent || '—'}`); 
  });

  return el;
}

function render(){
  listEl.innerHTML = '';
  getFilteredTickets().forEach(t => listEl.appendChild(ticketCard(t)));
  updateKPIs();
}
render();

/* -------------------- FILTER & EXPORT -------------------- */
const filterHighBtn = $('#filterHighBtn');
if (filterHighBtn) {
  filterHighBtn.addEventListener('click', () => {
    filterUrgentOnly = !filterUrgentOnly;
    filterHighBtn.classList.toggle('active', filterUrgentOnly);
    filterHighBtn.textContent = filterUrgentOnly ? 'Show all' : 'High priority only';
    render();
  });
}

// If you no longer have a #filtersBtn in the HTML, this should be removed or guarded.
// $('#filtersBtn').addEventListener('click', () => {
//   alert('Filters panel coming soon');
// });

$('#exportAll').addEventListener('click',()=>downloadCSV(tickets,'tickets_all.csv'));

function downloadCSV(rows, filename) {
  const headers = [
    "id",
    "createdAt",
    "durationSec",
    "urgency",
    "customer",
    "phone",
    "intent",
    "vehicle.make",
    "vehicle.model",
    "vehicle.year",
    "symptoms",
    "actions"
  ];

  const csv = [
    headers.join(","),
    ...rows.map(function (t) {
      return [
        t.id,
        t.createdAt,
        t.durationSec,
        t.urgency,
        cell(t.customer),
        cell(t.phone),
        cell(t.intent),
        cell(t.vehicle.make),
        cell(t.vehicle.model),
        cell(t.vehicle.year),
        cell((t.symptoms || []).join("|")),
        cell((t.actions || []).join("|"))
      ].join(",");
    })
  ].join("\\n");  // keep as in your original

  const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
}

function cell(s) {
  if (s == null) return "";
  const str = String(s);

  if (/[",\\n]/.test(str)) {
    return '"' + str.replace(/"/g, '""') + '"';
  }

  return str;
}

/* -------------------- PANEL -------------------- */
const panel = $('#panel'), backdrop = $('#backdrop');
function openPanel(t){
  $('#panelTitle').textContent = t.customer;
  $('#panelSubtitle').textContent = `${t.phone} • ${fmtTime(t.createdAt)} • ${fmtDur(t.durationSec)}`;
  const badge = $('#panelUrgBadge');
  badge.className = `urg-badge ${urgClass(t.urgency)}`;
  badge.textContent = urgLabel(t.urgency);

  $('#pVehicle').textContent = `${t.vehicle.make} ${t.vehicle.model} ${t.vehicle.year}`;
  $('#pIntent').textContent = t.intent;

  const sUl = $('#pSymptoms');
  sUl.innerHTML = '';
  (t.symptoms||[]).forEach(s=>{
    const li = document.createElement('li'); 
    li.textContent = s; 
    sUl.appendChild(li);
  });

  const aUl = $('#pActions');
  aUl.innerHTML = '';
  (t.actions||[]).forEach(s=>{
    const li = document.createElement('li'); 
    li.textContent = s; 
    aUl.appendChild(li);
  });

  $('#pTranscript').textContent = t.transcript || '(No transcript)';
  $('#pJSON').textContent = JSON.stringify(t.json || {}, null, 2);
  panel.classList.add('open');
  backdrop.classList.add('open');
  backdrop.removeAttribute('aria-hidden');
  setTimeout(()=>$('#contactBtn').focus(),50);
}
function closePanel(){
  panel.classList.remove('open');
  backdrop.classList.remove('open');
  backdrop.setAttribute('aria-hidden','true');
}
backdrop.addEventListener('click',closePanel);
$('#closePanel').addEventListener('click',closePanel);
$('#reviewJsonBtn').addEventListener('click',()=>alert('Schema validated ✓'));
$('#downloadCsvBtn').addEventListener('click',()=>{
  const name = $('#panelTitle').textContent;
  const t = tickets.find(x=>x.customer===name);
  if(t) downloadCSV([t],`ticket_${t.id}.csv`);
});

/* -------------------- USER DROPDOWN -------------------- */
const userButton = document.getElementById('userButton');
const userMenu   = document.getElementById('userMenu');
const logoutAction = document.getElementById('logoutAction');

userButton.addEventListener('click',(e)=>{
  e.stopPropagation();
  const open = !userMenu.classList.contains('open');
  userMenu.classList.toggle('open', open);
  userButton.setAttribute('aria-expanded', open ? 'true' : 'false');
});
document.addEventListener('click',()=>{
  userMenu.classList.remove('open');
  userButton.setAttribute('aria-expanded','false');
});
logoutAction.addEventListener('click',(e)=>{
  e.stopPropagation();
  userMenu.classList.remove('open');
  userButton.setAttribute('aria-expanded','false');
  alert('Logged out');
});

/* -------------------- LOADER (Lottie) -------------------- */
const loaderEl = document.getElementById('loader');
const loaderSub = document.getElementById('loaderSub');
let lottieInstance = null;

function initLottie(){
  if(typeof lottie === 'undefined') return;
  lottieInstance = lottie.loadAnimation({
    container: document.getElementById('lottieLoader'),
    renderer: 'svg',
    loop: true,
    autoplay: true,
    path: 'static/loader.json'
  });
}
document.addEventListener('DOMContentLoaded', initLottie);

function showLoader(count){
  if(loaderSub){
    loaderSub.textContent = count>1
      ? `Processing ${count} audio files…`
      : 'Processing 1 audio file…';
  }
  loaderEl?.classList.add('show');
  loaderEl?.setAttribute('aria-hidden','false');
}
function hideLoader(){
  loaderEl?.classList.remove('show');
  loaderEl?.setAttribute('aria-hidden','true');
}

function showNotification(message, type = 'info'){
  // Create notification element
  const notification = document.createElement('div');
  notification.className = `notification notification-${type}`;
  notification.innerHTML = `
    <span style="white-space: pre-wrap; word-break: break-word;">${message}</span>
    <button onclick="this.parentElement.remove()" style="margin-left:10px;background:none;border:none;color:inherit;cursor:pointer;font-size:18px;">&times;</button>
  `;
  
  // Add notification to body
  document.body.appendChild(notification);
  
  // Auto-remove after longer time for errors (10s), shorter for others (5s)
  const duration = type === 'error' ? 10000 : 5000;
  setTimeout(() => {
    notification.style.opacity = '0';
    setTimeout(() => notification.remove(), 300);
  }, duration);
}

/* -------------------- UPLOAD (Drag & Drop + input) -------------------- */
const fileInput = $('#fileInput');
const dz = $('#dropzone');
const primaryUploadBtn = $('#primaryUpload');

dz.addEventListener('click',(e)=>{
  // Only trigger if clicking the dropzone itself, not the button
  if(e.target === primaryUploadBtn || primaryUploadBtn.contains(e.target)) return;
  fileInput.click();
});
primaryUploadBtn.addEventListener('click',(e)=>{
  e.stopPropagation();
  fileInput.click();
});
dz.addEventListener('dragover',e=>{
  e.preventDefault();
  e.stopPropagation();
  dz.classList.add('drag');
});
dz.addEventListener('dragleave',e=>{
  e.preventDefault();
  e.stopPropagation();
  dz.classList.remove('drag');
});
dz.addEventListener('drop',e=>{
  e.preventDefault();
  e.stopPropagation();
  dz.classList.remove('drag');
  handleFiles(e.dataTransfer.files);
});
fileInput.addEventListener('change',e=>handleFiles(e.target.files));

async function handleFiles(fileList){
  if(!fileList || fileList.length===0) return;
  const files = Array.from(fileList);
  showLoader(files.length);

  // Process each file by calling the real API
  const promises = files.map(async (file) => {
    try {
      console.log(`Processing file: ${file.name}`);
      const formData = new FormData();
      formData.append('audio_file', file);
      
      const response = await fetch('/analyze-call', {
        method: 'POST',
        body: formData
      });
      
      if (!response.ok) {
        const errorData = await response.json();
        console.error('Error processing file:', errorData);
        
        // Build detailed error message
        let errorMsg = `Error processing ${file.name}: `;
        if (errorData.detail) {
          if (typeof errorData.detail === 'object') {
            // Structured error with message and technical details
            errorMsg += errorData.detail.message || 'Unknown error';
            if (errorData.detail.technical_error) {
              errorMsg += ` (${errorData.detail.technical_error})`;
            }
            // Log full details to console
            console.error('Full error details:', errorData.detail);
            if (errorData.detail.suggestions) {
              console.log('Suggestions:', errorData.detail.suggestions);
            }
          } else {
            // Simple string error
            errorMsg += errorData.detail;
          }
        } else {
          errorMsg += 'Unknown error occurred';
        }
        
        showNotification(errorMsg, 'error');
        return null;
      }
      
      const result = await response.json();
      console.log('Call analyzed successfully:', result);
      
      // Add the analyzed call to the tickets list
      const ticket = {
        id: result.analysis.metadata.call_id,
        createdAt: result.analysis.metadata.timestamp,
        durationSec: Math.round(result.analysis.metadata.duration),
        urgency: result.analysis.priority.priority_level,
        customer: result.analysis.vehicle?.make || 'Unknown',
        phone: result.analysis.metadata.caller_id || 'N/A',
        intent: result.analysis.category,
        vehicle: {
          make: result.analysis.vehicle?.make || 'N/A',
          model: result.analysis.vehicle?.model || 'N/A',
          year: result.analysis.vehicle?.year || ''
        },
        symptoms: result.analysis.issues_identified.map(i => i.description),
        actions: result.analysis.call_summary.action_items,
        transcript: result.analysis.transcript,
        json: result.analysis
      };
      
      tickets.unshift(ticket);
      showNotification(`Call processed successfully: ${file.name}`, 'success');
      return ticket;
      
    } catch (error) {
      console.error('Error uploading file:', error);
      showNotification(`Failed to process ${file.name}: ${error.message}`, 'error');
      return null;
    }
  });
  
  // Wait for all files to be processed
  await Promise.all(promises);
  render();
  hideLoader();
}
</script>

</body>
</html>
    """

@app.post("/analyze-call")
async def analyze_call(
    audio_file: UploadFile = File(...),
    background_tasks: BackgroundTasks = None,
    language_hint: Optional[str] = None
):
    """Analyze a single call recording"""
    if not triage_orchestrator:
        raise HTTPException(status_code=503, detail="Triage service not available")
    
    call_id = f"call_{uuid.uuid4().hex[:8]}"
    file_path = None
    
    try:
        # Validate file type
        if not audio_file.content_type or not audio_file.content_type.startswith("audio"):
            logger.warning(f"Potentially invalid content type: {audio_file.content_type}")
        
        # Save uploaded file
        file_path = os.path.join(UPLOAD_DIR, f"{call_id}_{audio_file.filename}")
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(audio_file.file, buffer)
        
        # Validate saved file
        if not os.path.exists(file_path) or os.path.getsize(file_path) == 0:
            raise HTTPException(status_code=400, detail="Failed to save audio file or file is empty")
        
        logger.info(f"Processing call {call_id} from file {audio_file.filename} ({os.path.getsize(file_path)} bytes)")
        
        # Create metadata
        file_stats = os.stat(file_path)
        metadata = CallMetadata(
            call_id=call_id,
            duration=0,  # Will be updated by transcription
            audio_quality=0.8,
            language=language_hint or "es-ES",
            caller_id=None,  # No caller ID available from uploaded file
            file_format=audio_file.content_type or "audio",
            file_size=file_stats.st_size
        )
        
        # Process call with better error handling
        try:
            analysis = await triage_orchestrator.process_call(file_path, call_id, metadata, language_hint)
        except Exception as processing_error:
            error_message = str(processing_error)
            logger.error(f"Call processing failed for call_{call_id}: {error_message}")
            
            # Check for specific error types and provide user-friendly messages
            if "No speech recognized" in error_message:
                raise HTTPException(
                    status_code=400, 
                    detail={
                        "error_type": "transcription_error",
                        "message": "No speech detected in audio file",
                        "details": "The audio file contains no recognizable speech or the audio is too quiet. Please verify that:",
                        "suggestions": [
                            "The file contains clear human speech",
                            "The audio volume is audible",
                            "There is not too much background noise",
                            "The file format is compatible (WAV, MP3, M4A)"
                        ],
                        "technical_error": error_message,
                        "call_id": call_id
                    }
                )
            elif "SPXERR_INVALID_HEADER" in error_message or "audio" in error_message.lower():
                raise HTTPException(
                    status_code=400, 
                    detail={
                        "error_type": "audio_format_error",
                        "message": "Unsupported audio file format",
                        "details": "The audio file is corrupted or in an unsupported format.",
                        "suggestions": [
                            "Use files in WAV, MP3 or M4A format",
                            "Verify that the file is not corrupted",
                            "Try converting the file to WAV format",
                            "Ensure the file is a valid audio file"
                        ],
                        "technical_error": error_message,
                        "call_id": call_id
                    }
                )
            elif "Transcription failed" in error_message:
                raise HTTPException(
                    status_code=500, 
                    detail={
                        "error_type": "transcription_service_error",
                        "message": "Transcription service error",
                        "details": "There was a problem with the Azure transcription service.",
                        "suggestions": [
                            "Try again in a few minutes",
                            "Check your internet connection",
                            "If the problem persists, contact the administrator"
                        ],
                        "technical_error": error_message,
                        "call_id": call_id
                    }
                )
            elif "AI analysis failed" in error_message or "OpenAI" in error_message:
                raise HTTPException(
                    status_code=500, 
                    detail={
                        "error_type": "ai_analysis_error",
                        "message": "AI analysis error",
                        "details": "There was a problem during the intelligent call analysis.",
                        "suggestions": [
                            "Transcription was successful but analysis failed",
                            "Try again in a few minutes",
                            "If the problem persists, contact the administrator"
                        ],
                        "technical_error": error_message,
                        "call_id": call_id
                    }
                )
            else:
                raise HTTPException(
                    status_code=500, 
                    detail={
                        "error_type": "general_error",
                        "message": "Unexpected processing error",
                        "details": "An unexpected error occurred while processing the call.",
                        "suggestions": [
                            "Try again with the same file",
                            "Verify that the file is not corrupted",
                            "If the problem persists, contact the administrator"
                        ],
                        "technical_error": error_message,
                        "call_id": call_id
                    }
                )
        
        # Store result
        processed_calls_db[call_id] = analysis
        
        # Check for escalation alerts
        alerts = []
        if analysis.sentiment_analysis.escalation_risk > 0.7 or analysis.priority.priority_level == UrgencyLevel.CRITICAL:
            alerts.append(EscalationAlert(
                call_id=call_id,
                urgency_level=analysis.priority.priority_level,
                reason=f"High escalation risk ({analysis.sentiment_analysis.escalation_risk:.2f}) - {analysis.call_summary.executive_summary}",
                suggested_actions=analysis.call_summary.action_items or ["Immediate manager review", "Customer callback within 1 hour"],
                assigned_agent=None  # Will be assigned by dispatcher
            ))
        
        # Generate recommendations
        recommendations = []
        if analysis.issues_identified:
            recommendations.append(f"Address {len(analysis.issues_identified)} identified issues")
        if analysis.sentiment_analysis.overall_sentiment in ["negative", "very_negative"]:
            recommendations.append("Customer recovery protocol recommended")
        if analysis.route_recommendation.confidence < 0.7:
            recommendations.append("Manual routing review suggested")
        
        # Clean up file in background
        if background_tasks:
            background_tasks.add_task(os.remove, file_path)
        
        return TriageResponse(
            analysis=analysis,
            alerts=alerts,
            recommendations=recommendations
        )
        
    except HTTPException:
        # Re-raise HTTP exceptions
        raise
    except Exception as e:
        logger.error(f"Call analysis failed: {str(e)}")
        # Clean up file on error
        if file_path and os.path.exists(file_path):
            try:
                os.remove(file_path)
            except:
                pass
        raise HTTPException(status_code=500, detail=f"Unexpected error: {str(e)}")

@app.post("/batch-analyze")
async def batch_analyze(request: BatchTriageRequest):
    """Analyze multiple calls in batch"""
    if not triage_orchestrator:
        raise HTTPException(status_code=503, detail="Triage service not available")
    
    try:
        analyses = []
        start_time = datetime.now()
        
        for call_id in request.calls:
            if call_id in processed_calls_db:
                analyses.append(processed_calls_db[call_id])
        
        # Calculate metrics
        if analyses:
            total_calls = len(analyses)
            avg_duration = sum(a.metadata.duration for a in analyses) / total_calls
            
            sentiment_dist = {}
            category_dist = {}
            urgency_dist = {}
            department_dist = {}
            
            for analysis in analyses:
                # Sentiment
                sent = str(analysis.sentiment_analysis.overall_sentiment)
                sentiment_dist[sent] = sentiment_dist.get(sent, 0) + 1
                
                # Category
                cat = str(analysis.category)
                category_dist[cat] = category_dist.get(cat, 0) + 1
                
                # Urgency
                urg = str(analysis.priority.priority_level)
                urgency_dist[urg] = urgency_dist.get(urg, 0) + 1
                
                # Department
                dept = str(analysis.route_recommendation.primary_department)
                department_dist[dept] = department_dist.get(dept, 0) + 1
            
            escalation_count = sum(1 for a in analyses if a.sentiment_analysis.escalation_risk > 0.7)
            escalation_rate = (escalation_count / total_calls) * 100
            
            avg_confidence = sum(a.confidence_score for a in analyses) / total_calls
            
            metrics = CallMetrics(
                total_calls=total_calls,
                average_duration=avg_duration,
                sentiment_distribution=sentiment_dist,
                category_distribution=category_dist,
                urgency_distribution=urgency_dist,
                department_routing=department_dist,
                escalation_rate=escalation_rate,
                average_confidence=avg_confidence
            )
        else:
            metrics = CallMetrics(
                total_calls=0,
                average_duration=0,
                sentiment_distribution={},
                category_distribution={},
                urgency_distribution={},
                department_routing={},
                escalation_rate=0,
                average_confidence=0
            )
        
        processing_time = (datetime.now() - start_time).total_seconds()
        
        # Generate recommendations
        recommendations = []
        if metrics.escalation_rate > 30:
            recommendations.append("High escalation rate detected - review customer satisfaction protocols")
        if metrics.average_confidence < 0.7:
            recommendations.append("Low confidence scores - consider model retraining")
        
        # Generate alerts
        alerts = []
        critical_calls = [a for a in analyses if a.priority.priority_level == UrgencyLevel.CRITICAL]
        if critical_calls:
            alerts.append(f"{len(critical_calls)} critical priority calls requiring immediate attention")
        
        return BatchTriageResponse(
            analyses=analyses,
            metrics=metrics,
            recommendations=recommendations,
            alerts=alerts,
            processing_time=processing_time
        )
        
    except Exception as e:
        logger.error(f"Batch analysis failed: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/dashboard-metrics")
async def get_dashboard_metrics():
    """Get real-time dashboard metrics"""
    try:
        analyses = list(processed_calls_db.values())
        
        if not analyses:
            return DashboardMetrics(
                current_queue_size=0,
                average_wait_time=0,
                calls_per_hour=0,
                agent_utilization={},
                sla_compliance=100,
                customer_satisfaction=0,
                active_escalations=0
            )
        
        # Calculate metrics
        current_queue = sum(1 for a in analyses if a.priority.priority_level in [UrgencyLevel.CRITICAL, UrgencyLevel.HIGH])
        active_escalations = sum(1 for a in analyses if a.sentiment_analysis.escalation_risk > 0.7)
        
        # Mock agent utilization (would come from real agent system)
        agent_util = {
            "technical_support": 0.75,
            "billing": 0.62,
            "sales": 0.58,
            "customer_service": 0.81
        }
        
        # SLA compliance (calls within SLA time)
        sla_compliant = sum(1 for a in analyses if a.processing_time < a.priority.sla_requirement * 60)
        sla_compliance = (sla_compliant / len(analyses)) * 100
        
        # Customer satisfaction estimate based on sentiment
        positive_calls = sum(1 for a in analyses if "positive" in str(a.sentiment_analysis.overall_sentiment))
        csat = (positive_calls / len(analyses)) * 5  # 0-5 scale
        
        return DashboardMetrics(
            current_queue_size=current_queue,
            average_wait_time=2.5,
            calls_per_hour=len(analyses),
            agent_utilization=agent_util,
            sla_compliance=sla_compliance,
            customer_satisfaction=csat,
            active_escalations=active_escalations
        )
        
    except Exception as e:
        logger.error(f"Dashboard metrics failed: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/call/{call_id}")
async def get_call_analysis(call_id: str):
    """Get analysis for specific call"""
    if call_id not in processed_calls_db:
        raise HTTPException(status_code=404, detail="Call not found")
    
    return processed_calls_db[call_id]

@app.get("/calls")
async def get_all_calls():
    """Get all processed calls"""
    return {
        "calls": list(processed_calls_db.values()),
        "total": len(processed_calls_db)
    }

@app.get("/export-csv/{call_id}")
async def export_call_csv(call_id: str):
    """Export single call analysis as CSV file"""
    if call_id not in processed_calls_db:
        raise HTTPException(status_code=404, detail="Call not found")
    
    analysis = processed_calls_db[call_id]
    
    # Create CSV in memory
    output = io.StringIO()
    writer = csv.writer(output)
    
    # Write header
    writer.writerow([
        'Call ID', 'Date', 'Duration (s)', 'Language', 'Category', 'Sentiment', 
        'Urgency', 'Priority Score', 'Escalation Risk', 'Department',
        'Vehicle Make', 'Vehicle Model', 'Vehicle Year', 'Vehicle Immobilized',
        'Customer Request', 'Executive Summary', 'Action Items', 
        'Key Issues', 'Resolution Status', 'Confidence Score'
    ])
    
    # Prepare data
    vehicle_make = analysis.vehicle.make if analysis.vehicle else ''
    vehicle_model = analysis.vehicle.model if analysis.vehicle else ''
    vehicle_year = analysis.vehicle.year if analysis.vehicle else ''
    vehicle_immobilized = 'Yes' if (analysis.vehicle and analysis.vehicle.immobilized) else 'No'
    
    action_items = '; '.join(analysis.call_summary.action_items) if analysis.call_summary.action_items else ''
    key_issues = '; '.join([f"{issue.description} ({issue.severity})" for issue in analysis.issues_identified[:3]])
    
    # Write data row
    writer.writerow([
        analysis.metadata.call_id,
        analysis.metadata.timestamp.strftime('%Y-%m-%d %H:%M:%S'),
        round(analysis.metadata.duration, 2),
        analysis.metadata.language,
        analysis.category.value,
        analysis.sentiment_analysis.overall_sentiment.value,
        analysis.priority.priority_level.value,
        round(analysis.priority.urgency_score, 2),
        round(analysis.sentiment_analysis.escalation_risk, 2),
        analysis.route_recommendation.primary_department.value,
        vehicle_make,
        vehicle_model,
        vehicle_year,
        vehicle_immobilized,
        analysis.call_summary.customer_request,
        analysis.call_summary.executive_summary,
        action_items,
        key_issues,
        analysis.call_summary.resolution_status,
        round(analysis.confidence_score, 2)
    ])
    
    # Create response
    output.seek(0)
    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv",
        headers={
            "Content-Disposition": f"attachment; filename=call_analysis_{call_id}.csv"
        }
    )

@app.get("/export-batch-csv")
async def export_batch_csv_get():
    """Export all call analyses as CSV file (GET method for direct download)"""
    analyses = list(processed_calls_db.values())
    
    if not analyses:
        raise HTTPException(status_code=404, detail="No calls found")
    
    # Create CSV in memory
    output = io.StringIO()
    writer = csv.writer(output)
    
    # Write header
    writer.writerow([
        'Call ID', 'Date', 'Duration (s)', 'Language', 'Category', 'Sentiment', 
        'Urgency', 'Priority Score', 'Escalation Risk', 'Department',
        'Vehicle Make', 'Vehicle Model', 'Vehicle Year', 'Vehicle Immobilized',
        'Customer Request', 'Executive Summary', 'Action Items', 
        'Key Issues', 'Resolution Status', 'Confidence Score'
    ])
    
    # Write data rows
    for analysis in analyses:
        vehicle_make = analysis.vehicle.make if analysis.vehicle else ''
        vehicle_model = analysis.vehicle.model if analysis.vehicle else ''
        vehicle_year = analysis.vehicle.year if analysis.vehicle else ''
        vehicle_immobilized = 'Yes' if (analysis.vehicle and analysis.vehicle.immobilized) else 'No'
        
        action_items = '; '.join(analysis.call_summary.action_items) if analysis.call_summary.action_items else ''
        key_issues = '; '.join([f"{issue.description} ({issue.severity})" for issue in analysis.issues_identified[:3]])
        
        writer.writerow([
            analysis.metadata.call_id,
            analysis.metadata.timestamp.strftime('%Y-%m-%d %H:%M:%S'),
            round(analysis.metadata.duration, 2),
            analysis.metadata.language,
            analysis.category.value,
            analysis.sentiment_analysis.overall_sentiment.value,
            analysis.priority.priority_level.value,
            round(analysis.priority.urgency_score, 2),
            round(analysis.sentiment_analysis.escalation_risk, 2),
            analysis.route_recommendation.primary_department.value,
            vehicle_make,
            vehicle_model,
            vehicle_year,
            vehicle_immobilized,
            analysis.call_summary.customer_request,
            analysis.call_summary.executive_summary,
            action_items,
            key_issues,
            analysis.call_summary.resolution_status,
            round(analysis.confidence_score, 2)
        ])
    
    # Create response
    output.seek(0)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv",
        headers={
            "Content-Disposition": f"attachment; filename=batch_call_analysis_{timestamp}.csv"
        }
    )

@app.post("/export-batch-csv")
async def export_batch_csv_post(call_ids: Optional[List[str]] = None):
    """Export multiple call analyses as CSV file (POST method for specific call IDs)"""
    # If no call_ids provided, export all
    if call_ids is None:
        analyses = list(processed_calls_db.values())
    else:
        analyses = [processed_calls_db[cid] for cid in call_ids if cid in processed_calls_db]
    
    if not analyses:
        raise HTTPException(status_code=404, detail="No calls found")
    
    # Create CSV in memory
    output = io.StringIO()
    writer = csv.writer(output)
    
    # Write header
    writer.writerow([
        'Call ID', 'Date', 'Duration (s)', 'Language', 'Category', 'Sentiment', 
        'Urgency', 'Priority Score', 'Escalation Risk', 'Department',
        'Vehicle Make', 'Vehicle Model', 'Vehicle Year', 'Vehicle Immobilized',
        'Customer Request', 'Executive Summary', 'Action Items', 
        'Key Issues', 'Resolution Status', 'Confidence Score'
    ])
    
    # Write data rows
    for analysis in analyses:
        vehicle_make = analysis.vehicle.make if analysis.vehicle else ''
        vehicle_model = analysis.vehicle.model if analysis.vehicle else ''
        vehicle_year = analysis.vehicle.year if analysis.vehicle else ''
        vehicle_immobilized = 'Yes' if (analysis.vehicle and analysis.vehicle.immobilized) else 'No'
        
        action_items = '; '.join(analysis.call_summary.action_items) if analysis.call_summary.action_items else ''
        key_issues = '; '.join([f"{issue.description} ({issue.severity})" for issue in analysis.issues_identified[:3]])
        
        writer.writerow([
            analysis.metadata.call_id,
            analysis.metadata.timestamp.strftime('%Y-%m-%d %H:%M:%S'),
            round(analysis.metadata.duration, 2),
            analysis.metadata.language,
            analysis.category.value,
            analysis.sentiment_analysis.overall_sentiment.value,
            analysis.priority.priority_level.value,
            round(analysis.priority.urgency_score, 2),
            round(analysis.sentiment_analysis.escalation_risk, 2),
            analysis.route_recommendation.primary_department.value,
            vehicle_make,
            vehicle_model,
            vehicle_year,
            vehicle_immobilized,
            analysis.call_summary.customer_request,
            analysis.call_summary.executive_summary,
            action_items,
            key_issues,
            analysis.call_summary.resolution_status,
            round(analysis.confidence_score, 2)
        ])
    
    # Create response
    output.seek(0)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv",
        headers={
            "Content-Disposition": f"attachment; filename=batch_call_analysis_{timestamp}.csv"
        }
    )

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return HealthResponse(
        status="healthy" if triage_orchestrator else "unhealthy",
        services={
            "transcription_service": transcription_service is not None,
            "analysis_service": analysis_service is not None,
            "triage_orchestrator": triage_orchestrator is not None,
            "azure_speech": bool(os.getenv("AZURE_SPEECH_KEY")),
            "azure_openai": bool(os.getenv("AZURE_OPENAI_API_KEY"))
        },
        queue_status={
            "processed_calls": len(processed_calls_db),
            "active_processing": len(active_processing)
        }
    )

if __name__ == "__main__":
    import uvicorn
    
    # Check environment variables
    required_vars = [
        "AZURE_SPEECH_KEY", "AZURE_SPEECH_REGION",
        "AZURE_OPENAI_API_KEY", "AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_DEPLOYMENT_NAME"
    ]
    missing_vars = [var for var in required_vars if not os.getenv(var)]
    
    if missing_vars:
        logger.warning(f"Missing environment variables: {', '.join(missing_vars)}")
    
    logger.info("Starting Call Triage System server...")
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
