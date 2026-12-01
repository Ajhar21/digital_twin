"""
UI Presentation, Theme & Custom Styling Module (`styles.py`).

Provides executive branding metadata, client-facing live consultation copy,
starter prompts, and responsive light/dark-aware CSS for the Gradio ChatInterface.
"""

import sys

sys.dont_write_bytecode = True

APP_TITLE: str = "MD Ajharul Islam Akanda (Ajhar)"

APP_DESCRIPTION: str = """
<div class="twin-hero">
  <div class="twin-status-row">
    <span class="twin-live-pill">
      <span class="twin-live-dot" aria-hidden="true"></span>
      LIVE · AI Consultation Twin
    </span>
    <span class="twin-role-pill">AI Automation · Full-Stack Backend · Technical PM</span>
  </div>

  <p class="twin-lead">
    Welcome to the live digital twin of <strong>MD Ajharul Islam Akanda (Ajhar)</strong>.
    Explore verified case studies, system architectures, and delivery metrics across
    <strong>autonomous AI agents</strong> (<code>LangGraph</code>, <code>RAG</code>, <code>MCP</code>),
    <strong>CRM &amp; revenue workflow automation</strong> (<code>n8n</code>, <code>Make.com</code>, <code>GoHighLevel</code>),
    and <strong>enterprise backend engineering</strong> (<code>Python/FastAPI</code>, <code>Java/Spring Boot</code>, <code>PostgreSQL</code>).
  </p>

  <div class="twin-metrics">
    <span class="twin-metric"><strong>75%</strong> Faster AI Support</span>
    <span class="twin-metric"><strong>18+ hrs/wk</strong> Ops Saved</span>
    <span class="twin-metric"><strong>99.9%</strong> Fintech Uptime</span>
    <span class="twin-metric"><strong>~4 yrs</strong> Production Systems</span>
  </div>

  <p class="twin-cta">
    All responses are grounded in Ajhar's verified engineering portfolio and audited for accuracy and business relevance.
    Ask a technical question below or <strong>share your work email anytime</strong> to schedule a discovery call.
  </p>
</div>
""".strip()

EXAMPLE_PROMPTS: list[str] = [
    "How can you automate our agency's lead qualification and CRM workflows using n8n and GoHighLevel?",
    "Walk me through your production RAG and LangGraph architecture that cut support response times by 75%.",
    "What is your enterprise backend track record with Java/Spring Boot, Python/FastAPI, and fintech systems?",
    "I'd like to scope a custom AI automation project or book a discovery call with Ajhar.",
]

CUSTOM_CSS: str = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');

.gradio-container {
    --twin-bg: #f8fafc;
    --twin-surface: #ffffff;
    --twin-surface-subtle: #f1f5f9;
    --twin-border: rgba(15, 23, 42, 0.09);
    --twin-border-strong: rgba(15, 23, 42, 0.16);
    --twin-text: #0f172a;
    --twin-text-secondary: #334155;
    --twin-text-muted: #64748b;
    --twin-accent: #2563eb;
    --twin-accent-hover: #1d4ed8;
    --twin-accent-soft: rgba(37, 99, 235, 0.08);
    --twin-live: #10b981;
    --twin-live-text: #047857;
    --twin-live-bg: rgba(16, 185, 129, 0.10);
    --twin-live-border: rgba(16, 185, 129, 0.28);
    --twin-shadow: 0 1px 3px rgba(15, 23, 42, 0.04), 0 10px 30px -12px rgba(15, 23, 42, 0.08);

    --body-background-fill: var(--twin-bg) !important;
    --block-background-fill: var(--twin-surface) !important;
    --block-border-color: var(--twin-border) !important;
    --color-accent: var(--twin-accent) !important;
    --button-primary-background-fill: linear-gradient(135deg, #2563eb 0%, #1d4ed8 100%) !important;
    --button-primary-background-fill-hover: linear-gradient(135deg, #1d4ed8 0%, #1e40af 100%) !important;
    --button-primary-text-color: #ffffff !important;
    --input-background-fill: var(--twin-surface) !important;
    --input-border-color: var(--twin-border-strong) !important;

    max-width: 980px !important;
    margin: 0 auto !important;
    padding: 1.5rem 1.25rem 2rem !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif !important;
    color: var(--twin-text) !important;
    background:
        radial-gradient(ellipse 85% 42% at 50% -12%, rgba(37, 99, 235, 0.09), transparent 70%),
        var(--twin-bg) !important;
}

.dark .gradio-container {
    --twin-bg: #0b1120;
    --twin-surface: #111827;
    --twin-surface-subtle: #1e293b;
    --twin-border: rgba(148, 163, 184, 0.16);
    --twin-border-strong: rgba(148, 163, 184, 0.28);
    --twin-text: #f8fafc;
    --twin-text-secondary: #cbd5e1;
    --twin-text-muted: #94a3b8;
    --twin-accent: #3b82f6;
    --twin-accent-hover: #2563eb;
    --twin-accent-soft: rgba(59, 130, 246, 0.14);
    --twin-live: #10b981;
    --twin-live-text: #34d399;
    --twin-live-bg: rgba(16, 185, 129, 0.14);
    --twin-live-border: rgba(52, 211, 153, 0.30);
    --twin-shadow: 0 2px 6px rgba(0, 0, 0, 0.25), 0 16px 36px -14px rgba(0, 0, 0, 0.55);

    background:
        radial-gradient(ellipse 85% 42% at 50% -12%, rgba(59, 130, 246, 0.16), transparent 70%),
        var(--twin-bg) !important;
}

/* Title Typography */
.gradio-container h1 {
    font-family: 'Plus Jakarta Sans', 'Inter', sans-serif !important;
    font-size: clamp(1.55rem, 2.5vw, 2.05rem) !important;
    font-weight: 800 !important;
    letter-spacing: -0.03em !important;
    color: var(--twin-text) !important;
    margin-bottom: 0.65rem !important;
    line-height: 1.2 !important;
}

/* Executive Hero Card */
.twin-hero {
    background: var(--twin-surface);
    border: 1px solid var(--twin-border);
    border-radius: 16px;
    padding: 1.25rem 1.4rem;
    box-shadow: var(--twin-shadow);
    margin-bottom: 0.75rem;
}

.twin-status-row {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.55rem;
    margin-bottom: 0.9rem;
}

.twin-live-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    padding: 0.28rem 0.75rem;
    border-radius: 9999px;
    font-size: 0.74rem;
    font-weight: 700;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    color: var(--twin-live-text);
    background: var(--twin-live-bg);
    border: 1px solid var(--twin-live-border);
}

.twin-live-dot {
    width: 8px;
    height: 8px;
    border-radius: 9999px;
    background: var(--twin-live);
    box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.65);
    animation: twin-pulse 2.2s infinite;
}

@keyframes twin-pulse {
    0% {
        box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.65);
    }
    70% {
        box-shadow: 0 0 0 7px rgba(16, 185, 129, 0);
    }
    100% {
        box-shadow: 0 0 0 0 rgba(16, 185, 129, 0);
    }
}

.twin-role-pill {
    display: inline-flex;
    align-items: center;
    padding: 0.28rem 0.75rem;
    border-radius: 9999px;
    font-size: 0.76rem;
    font-weight: 600;
    color: var(--twin-text-muted);
    background: var(--twin-surface-subtle);
    border: 1px solid var(--twin-border);
}

.twin-lead {
    margin: 0 0 0.95rem 0 !important;
    font-size: 0.95rem !important;
    line-height: 1.65 !important;
    color: var(--twin-text-secondary) !important;
}

.twin-lead strong {
    color: var(--twin-text);
    font-weight: 600;
}

.twin-lead code {
    font-size: 0.82rem;
    font-weight: 500;
    padding: 0.12rem 0.42rem;
    border-radius: 6px;
    background: var(--twin-surface-subtle);
    border: 1px solid var(--twin-border);
    color: var(--twin-text);
}

.twin-metrics {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
    margin-bottom: 0.95rem;
}

.twin-metric {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    padding: 0.36rem 0.72rem;
    border-radius: 10px;
    font-size: 0.8rem;
    font-weight: 500;
    color: var(--twin-text-secondary);
    background: var(--twin-surface-subtle);
    border: 1px solid var(--twin-border);
}

.twin-metric strong {
    color: var(--twin-accent);
    font-weight: 700;
}

.twin-cta {
    margin: 0 !important;
    padding: 0.65rem 0.9rem;
    border-radius: 10px;
    border-left: 3px solid var(--twin-accent);
    background: var(--twin-accent-soft);
    font-size: 0.87rem !important;
    line-height: 1.55 !important;
    color: var(--twin-text-secondary) !important;
}

.twin-cta strong {
    color: var(--twin-text);
    font-weight: 600;
}

/* Chatbot Surface & Message Bubbles */
.gradio-container [data-testid="chatbot"],
.gradio-container .chatbot {
    border-radius: 16px !important;
    border: 1px solid var(--twin-border) !important;
    background: var(--twin-surface) !important;
    box-shadow: var(--twin-shadow) !important;
}

.gradio-container .message {
    line-height: 1.65 !important;
    font-size: 0.95rem !important;
}

.gradio-container .message.user {
    background: linear-gradient(135deg, #2563eb 0%, #1d4ed8 100%) !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 14px 14px 4px 14px !important;
    box-shadow: 0 4px 14px -4px rgba(37, 99, 235, 0.45) !important;
}

.gradio-container .message.user * {
    color: #ffffff !important;
}

.gradio-container .message.bot {
    background: var(--twin-surface-subtle) !important;
    color: var(--twin-text) !important;
    border: 1px solid var(--twin-border) !important;
    border-radius: 14px 14px 14px 4px !important;
}

/* Example Prompt Chips */
.gradio-container .examples button,
.gradio-container .gallery-item {
    border-radius: 10px !important;
    border: 1px solid var(--twin-border) !important;
    background: var(--twin-surface) !important;
    color: var(--twin-text-secondary) !important;
    font-size: 0.85rem !important;
    font-weight: 500 !important;
    line-height: 1.45 !important;
    text-align: left !important;
    transition: transform 0.16s ease, border-color 0.16s ease, box-shadow 0.16s ease, color 0.16s ease !important;
}

.gradio-container .examples button:hover,
.gradio-container .gallery-item:hover {
    transform: translateY(-1px);
    border-color: var(--twin-accent) !important;
    color: var(--twin-text) !important;
    box-shadow: 0 6px 16px -8px rgba(37, 99, 235, 0.35) !important;
}

/* Input Composer & Primary Button */
.gradio-container textarea,
.gradio-container input[type="text"] {
    border-radius: 12px !important;
    font-size: 0.95rem !important;
    transition: border-color 0.15s ease, box-shadow 0.15s ease !important;
}

.gradio-container textarea:focus,
.gradio-container input[type="text"]:focus {
    border-color: var(--twin-accent) !important;
    box-shadow: 0 0 0 3px var(--twin-accent-soft) !important;
}

.gradio-container button.primary {
    border-radius: 12px !important;
    font-weight: 600 !important;
    letter-spacing: -0.01em !important;
    box-shadow: 0 4px 12px -4px rgba(37, 99, 235, 0.5) !important;
    transition: transform 0.15s ease, box-shadow 0.15s ease !important;
}

.gradio-container button.primary:hover {
    transform: translateY(-1px);
    box-shadow: 0 6px 18px -4px rgba(37, 99, 235, 0.6) !important;
}

/* Understated Footer */
.gradio-container footer {
    opacity: 0.55;
    font-size: 0.8rem !important;
    transition: opacity 0.2s ease;
}

.gradio-container footer:hover {
    opacity: 0.9;
}

/* Responsive Mobile Tuning */
@media (max-width: 640px) {
    .gradio-container {
        padding: 1rem 0.75rem 1.5rem !important;
    }
    .twin-hero {
        padding: 1rem 1rem;
        border-radius: 14px;
    }
    .twin-metric {
        font-size: 0.76rem;
        padding: 0.3rem 0.6rem;
    }
}
"""
