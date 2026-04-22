# PhishGuard AI: Multi-Modal Adaptive Phishing Detection

PhishGuard AI is a state-of-the-art phishing detection system that combines traditional heuristics with advanced Machine Learning models (BERT, GNN, and CNN) to provide real-time protection against malicious websites and emails.

---

## 1. System Overview

The project consists of two primary components:
1.  **FastAPI Backend**: A high-performance Python server that hosts the ML models, handles screenshot analysis, and manages the retraining pipeline.
2.  **Chrome Extension**: A user-facing frontend that intercepts web navigation, performs local heuristic checks, and communicates with the backend for deep analysis.

---

## 2. The 4-Tier Detection Architecture

PhishGuard employs a tiered defense-in-depth strategy to balance speed and accuracy.

### Tier 1: Whitelist Enforcement (Local)
*   **Mechanism**: Instant O(1) lookup against a localized list of top 100+ safest domains (e.g., google.com, amazon.com).
*   **Goal**: Minimize latency for known safe traffic.

### Tier 2: BERT NLP Analysis (Server-Side)
*   **Mechanism**: Uses a HuggingFace BERT model (`transformers`) to analyze page text and snippets.
*   **Capability**: Detects "Urgency Language" and semantic markers typical of phishing lures (e.g., "Account suspended", "Verify your identity").
*   **Optimization**: Implemented with lazy loading and thread-pool execution to prevent "Cold Start" timeouts on deployment platforms like Render.

### Tier 3: Domain Graph Analysis (GNN/MLP)
*   **Mechanism**: Analyzes the structural relationships of a domain (subdomains, TLDs, IP patterns).
*   **Model**: Initially uses a Graph Neural Network (GCN) with a robust MLP (Multi-Layer Perceptron) fallback if specific libraries are missing.
*   **Adaptivity**: Features an automated retraining pipeline that updates model weights based on user-submitted feedback.

### Tier 4: Visual & CNN Analysis (Server-Side)
*   **Mechanism**: Captures page screenshots using Playwright and analyzes them for brand impersonation.
*   **Visual Heuristics**: Even without a trained CNN, it detects:
    *   **Brand Title Mismatch**: (e.g., Title: "PayPal" but Domain: `evil.tk`).
    *   **Login Form Presence**: Detection of `input[type=password]`.
    *   **SSL Vulnerabilities**: Flagging financial brands running on non-HTTPS connections.
*   **Optimization**: Implements a 24-hour domain-hash based screenshot cache to reduce browser overhead.

---

## 3. Adaptive Retraining Pipeline

PhishGuard is designed to evolve. It features a "Human-in-the-Loop" feedback system:

1.  **Feedback Collection**: Users can "Report as Safe" or "Report as Phishing" directly from the extension UI.
2.  **Storage**: Feedback is stored in a thread-safe `feedback_data.jsonl` file.
3.  **Automatic Trigger**: When 50 new samples are collected, the backend triggers an asynchronous retraining task.
4.  **Atomic Swap**: New model weights are trained in the background and atomically swapped with the production weights to ensure zero downtime.
5.  **Analytics**: An admin dashboard allows maintainers to monitor model accuracy and feedback trends.

---

## 4. Extension Experience

The PhishGuard extension provides a premium, user-friendly interface:
*   **Dynamic Shield Icon**: Changes color (Green/Yellow/Red) based on the combined risk score.
*   **Circular Progress Ring**: A modern SVG-based visualizer for threat probability.
*   **Collapsible Tier Breakdown**: Allows technical users to see exactly which tier flagged a site.
*   **Adaptive Badge**: The extension icon on the Chrome toolbar updates with status markers (✓, ?, !) for instant feedback without opening the popup.

---

## 5. Deployment & Technical Stack

*   **Backend**: Python, FastAPI, PyTorch, Playwright, Scikit-Learn.
*   **Frontend**: HTML5, Vanilla JavaScript, CSS3 (Rich Aesthetics & Animations).
*   **Infrastructure**: Optimized for Render.com with a specific Docker configuration for managing Chromium dependencies.

---

## 6. Security Features
*   **Encryption**: All communication between the extension and backend happens over HTTPS.
*   **Admin Protection**: The retraining dashboard and analytics are protected by environment-variable gated passwords.
*   **Privacy**: Screenshots are cached using SHA-256 domain hashes; no PII (Personally Identifiable Information) from the page content is stored permanently beyond the necessary analysis period.

---

## Conclusion

PhishGuard AI represents a significant step forward in browser security, moving beyond static blocklists to a dynamic, multi-modal ensemble that learns from its environment and its users.
