# KYC ID Reader

A production-ready, server-side OCR/KIE pipeline for extracting structured data from national ID cards and passports. It processes document images in memory, runs OCR, extracts fields into structured JSON with per-field confidence scores, overall confidence, warnings, and processing metrics, designed for auto-fill workflows with manual confirmation safeguards.

This is not a single monolithic model. It is a modular pipeline combining preprocessing, quality gating, OCR, rule-based and learnable field extraction, validation, confidence scoring, and API delivery.

---

## Table of Contents

- [Features](#features)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
  - [Prerequisites](#prerequisites)
  - [Local Setup (Windows)](#local-setup-windows)
  - [Local Setup (Linux / macOS)](#local-setup-linux--macos)
  - [Docker](#docker)
- [Running Tests](#running-tests)
- [API Reference](#api-reference)
- [Architecture](#architecture)
  - [End-to-End Runtime Flow](#end-to-end-runtime-flow)
  - [Preprocessing & Quality Gate](#preprocessing--quality-gate)
  - [OCR Layer](#ocr-layer)
  - [Passport Extraction (MRZ-first)](#passport-extraction-mrz-first)
  - [ID Card Extraction (Rule-based)](#id-card-extraction-rule-based)
  - [Validation Rules](#validation-rules)
  - [Confidence Scoring](#confidence-scoring)
  - [Configuration](#configuration)
- [Training Scaffold (Phase B)](#training-scaffold-phase-b)
- [Tools & Utilities](#tools--utilities)
- [Security & Data Handling](#security--data-handling)
- [File Reference Index](#file-reference-index)
- [Roadmap](#roadmap)

---

## Features

- **FastAPI REST API** with `POST /extract`, `GET /health`, and `POST /debug/ocr` endpoints
- **In-memory processing** — no image persistence in the API layer
- **OpenCV preprocessing** — resize, contour-based document boundary detection, perspective warp
- **Quality gate** — blur, glare, and resolution checks with warning generation
- **PaddleOCR adapter** — robust compatibility layer across PaddleOCR 2.x and 3.x
- **Passport MRZ-first extraction** with TD3 check-digit validation and visual-zone fallback
- **ID card extraction** via anchor/regex/positional heuristics
- **Field validators** — date logic, document number format, sex normalization
- **Confidence scoring** — weighted per-field and overall confidence with policy caps
- **Training scaffold** — dataset preparation, baseline training, and evaluation scripts for KIE model development

---

## Tech Stack

| Component         | Technology                        |
|-------------------|-----------------------------------|
| Web Framework     | FastAPI 0.116.x                   |
| ASGI Server       | Uvicorn 0.35.x                    |
| Schema Validation | Pydantic 2.x                      |
| Image Processing  | OpenCV 4.12.x                     |
| OCR Engine        | PaddleOCR 3.2.x + PaddlePaddle    |
| Numerical         | NumPy 2.x                         |
| Testing           | pytest 8.x                        |
| Container         | Docker (Python 3.11-slim)         |

---

## Project Structure

```
kyc-id-reader/
├── app/                              # FastAPI application layer
│   ├── main.py                       # API endpoints and orchestration
│   ├── config.py                     # Configuration (thresholds, weights)
│   ├── schemas.py                    # Pydantic response models
│   └── __init__.py
├── core/                             # Core processing modules
│   ├── preprocess/
│   │   ├── normalize.py              # Document boundary detection, perspective warp
│   │   ├── quality.py                # Blur / glare / resolution quality gate
│   │   └── __init__.py
│   ├── ocr/
│   │   ├── paddle.py                 # PaddleOCR wrapper with version compatibility
│   │   └── __init__.py
│   ├── extract/
│   │   ├── passport_mrz.py           # MRZ parsing + passport field extraction
│   │   ├── idcard_rules.py           # Rule-based ID card field extraction
│   │   ├── validators.py             # Field validation and normalization
│   │   ├── confidence.py             # Confidence scoring logic
│   │   ├── utils.py                  # Text, date, and anchor utilities
│   │   └── __init__.py
│   └── __init__.py
├── training/                         # KIE training scaffolding (Phase B)
│   └── kie/
│       ├── prepare_dataset.py        # Label Studio export → training dataset
│       ├── train.py                  # Lightweight lexicon baseline trainer
│       ├── eval.py                   # Evaluation (accuracy, critical field errors)
│       └── __init__.py
├── tools/                            # Utility scripts
│   ├── visualize_ocr.py              # Draw OCR boxes on image for QA
│   └── sample_runner.py              # Batch extraction on folder
├── tests/                            # Unit tests
│   ├── test_passport_mrz.py          # MRZ check-digit and TD3 parsing tests
│   ├── test_idcard_extract.py        # Rule extraction on synthetic tokens
│   └── test_validators.py            # Validation / normalization tests
├── datasets/                         # Data governance
│   └── README.md                     # Data privacy and training policy
├── docker/
│   ├── Dockerfile                    # Python 3.11-slim, uvicorn 2 workers
│   └── docker-compose.yml            # Single service, port 8000
├── requirements.txt
├── pytest.ini
└── .gitignore
```

---

## Getting Started

### Prerequisites

- **Python 3.10 or 3.11** (Python 3.14 is not supported due to missing dependency wheels)
- `pip` package manager
- (Optional) Docker and Docker Compose for containerized deployment

### Local Setup (Windows)

**1. Install Python 3.11 (if not already installed)**

```powershell
winget install -e --id Python.Python.3.11
```

Close and reopen your terminal after installation.

**2. Create and activate a virtual environment**

```powershell
cd kyc-id-reader
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
```

**3. Install dependencies**

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**4. Run the API server**

```powershell
uvicorn app.main:app --reload
```

The server starts at `http://127.0.0.1:8000`. Open `http://127.0.0.1:8000/docs` for interactive API documentation.

### Local Setup (Linux / macOS)

```bash
cd kyc-id-reader
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
uvicorn app.main:app --reload
```

### Docker

```bash
docker-compose -f docker/docker-compose.yml up --build
```

The service starts on port `8000` with 2 uvicorn workers.

---

## Running Tests

```bash
pytest -q
```

Test coverage includes:
- MRZ check-digit correctness and TD3 parse shape
- ID card rule extraction on representative synthetic token samples
- Validator normalization and acceptance basics

---

## API Reference

### `GET /health`

Health check endpoint.

**Response:**
```json
{
  "status": "ok",
  "ocr_available": true,
  "ocr_error": null
}
```

If `ocr_available` is `false`, reinstall the OCR runtime:

```bash
pip install paddlepaddle==3.2.0 paddleocr==3.2.0
```

### `POST /extract`

Main production extraction endpoint.

**Form fields:**

| Field           | Type   | Required | Description                              |
|-----------------|--------|----------|------------------------------------------|
| `document_type` | string | Yes      | `"passport"` or `"id_card"`              |
| `image_front`   | file   | Yes      | JPEG or PNG front-side image             |
| `image_back`    | file   | No       | Optional back-side image (not persisted) |

**Example — passport extraction:**

```bash
curl -X POST "http://127.0.0.1:8000/extract" \
  -F "document_type=passport" \
  -F "image_front=@/path/to/passport.jpg"
```

**Example — ID card extraction:**

```bash
curl -X POST "http://127.0.0.1:8000/extract" \
  -F "document_type=id_card" \
  -F "image_front=@/path/to/id_front.jpg"
```

**Response:**
```json
{
  "document_type": "passport",
  "side": "front",
  "fields": {
    "surname":        { "value": "DOE",          "confidence": 0.95 },
    "name":           { "value": "JOHN",         "confidence": 0.93 },
    "date_of_birth":  { "value": "1990-05-15",   "confidence": 0.97 },
    "date_of_expiry": { "value": "2030-05-14",   "confidence": 0.96 },
    "passport_no":    { "value": "AB1234567",    "confidence": 0.98 },
    "nationality":    { "value": "ALB",          "confidence": 0.94 },
    "sex":            { "value": "M",            "confidence": 0.99 },
    "personal_no":    { "value": "I12345678A",   "confidence": 0.91 },
    "place_of_birth": { "value": "TIRANA",       "confidence": 0.85 },
    "authority":      { "value": "DPSHP TIRANE", "confidence": 0.80 },
    "date_of_issue":  { "value": "2020-05-14",   "confidence": 0.88 }
  },
  "overall_confidence": 0.93,
  "warnings": [],
  "processing_ms": {
    "preprocess": 45,
    "ocr": 320,
    "extract": 12,
    "total": 377
  }
}
```

### `POST /debug/ocr`

Returns OCR diagnostics including normalization metadata, raw OCR tokens, and parser inspection data. Disabled by default — requires environment variable `KYC_DEBUG_ENABLED=1`.

---

## Architecture

### End-to-End Runtime Flow

```
Request (POST /extract)
    │
    ▼
1. Validate document_type (passport | id_card)
    │
    ▼
2. Decode image bytes → OpenCV BGR image
    │
    ▼
3. Normalize document image
   ├─ Aspect-preserving resize (target width: 1400px)
   ├─ Grayscale + Canny edge detection
   ├─ 4-point document contour detection
   ├─ Perspective warp to rectangle
   └─ Warp sanity check (reject outputs < 45% of original)
    │
    ▼
4. Quality assessment
   ├─ Resolution check (min 900×600)
   ├─ Blur detection (Laplacian variance, threshold: 80.0)
   ├─ Glare detection (overexposed pixel ratio, max: 8%)
   └─ Warnings generated (processing continues regardless)
    │
    ▼
5. Run OCR on normalized image
   ├─ Primary OCR on full image
   └─ (Passport only) Additional MRZ crop + enhanced MRZ pass
    │
    ▼
6. Extract fields (branched by document type)
   ├─ Passport: MRZ-first → visual zone fallback → corrective overrides
   └─ ID Card: anchor finding → positional rules → line-based regex fallback
    │
    ▼
7. Validate and normalize extracted fields
    │
    ▼
8. Compute overall confidence (weighted average)
   ├─ Quality failure caps confidence ≤ 0.5
   └─ Low confidence (< 0.70) triggers manual review warning
    │
    ▼
9. Return structured JSON response
```

### Preprocessing & Quality Gate

**Document Normalization** (`core/preprocess/normalize.py`):

- `resize_keep_aspect()` — maintains aspect ratio when resizing to target width
- `find_document_contour()` — detects the 4-point document boundary using edge detection
- `perspective_warp()` — applies perspective transform to correct angle and skew
- `auto_rotate_upright()` — intentionally disabled; aggressive rotation was found to hurt passport OCR accuracy in practice
- Warp output is sanity-checked: results smaller than 45% of original are rejected

**Quality Gate** (`core/preprocess/quality.py`):

- Checks resolution, blur (Laplacian variance), and glare (saturated pixel ratio)
- Returns `QualityResult` with pass/fail boolean, metrics, and warnings
- Quality failures **do not block** processing — they add warnings and cap overall confidence to ≤ 0.5

### OCR Layer

**PaddleOCR Wrapper** (`core/ocr/paddle.py`):

A robust compatibility layer that handles differences between PaddleOCR 2.x and 3.x:

- Tries multiple inference paths (`ocr`/`predict`, BGR/RGB) and accepts the first success
- Parses nested and variable response structures into normalized `OCRToken` objects
- Graceful fallback: if PaddleOCR is unavailable, sets `available=False` and returns empty tokens
- Provides diagnostic inspection for troubleshooting parser/model mismatch

### Passport Extraction (MRZ-first)

File: `core/extract/passport_mrz.py` — the most sophisticated module in the system.

**Phase 1 — MRZ Parsing:**

- Crops the MRZ region (bottom 28% of image, configurable)
- Applies CLAHE contrast enhancement + adaptive threshold for low-light robustness
- Groups OCR tokens into line candidates
- Parses TD3 MRZ format:
  ```
  Line 1: P<XXX[SURNAME]<<[GIVEN_NAME]<<<...
  Line 2: [PASSPORT_NO][CHECK][NATIONALITY][DOB][CHECK][SEX][EXPIRY][CHECK][PERSONAL_NO][CHECK][COMPOSITE_CHECK]
  ```
- Validates check digits using weighted sum (7, 3, 1) modulo 10 per ICAO TD3 specification
- Scores and selects the best line pair via heuristics (e.g., 12 pts for `P<` prefix, 4 pts per valid check digit)
- Falls back to full-image token groups if MRZ crop fails

**Phase 2 — Visual Zone Extraction:**

After MRZ parsing, resolves fields not present in the MRZ:
- `place_of_birth`, `authority`, `date_of_issue`, `personal_no` (fallback)
- Uses anchor token detection, nearest/below-anchor positional matching, and line-based regex fallback

**Phase 3 — Corrective Overrides:**

If MRZ-parsed fields look suspicious (invalid check digit, non-matching identity text), the extractor overrides them with strong visual anchor matches.

### ID Card Extraction (Rule-based)

File: `core/extract/idcard_rules.py`

Uses OCR token geometry, anchors, and regex — no trained KIE model at runtime yet.

**Extracted fields:** `surname`, `name`, `nationality`, `place_of_birth`, `date_of_birth`, `date_of_issue`, `authority`, `card_no`, `sex`, `date_of_expiry`, `personal_no`

**Extraction strategy:**

1. **Anchor finding** — scan OCR tokens for field labels (supports both English and local-language labels)
2. **Positional rules** — find nearest value matching expected patterns (alphabetic for names, date patterns for dates, 3-letter codes for nationality)
3. **Line-based regex fallback** — scan line content if positional matching fails
4. **Missing field warnings** — explicitly tracks which required fields are absent

### Validation Rules

File: `core/extract/validators.py`

| Field             | Rule                                        |
|-------------------|---------------------------------------------|
| `date_of_birth`   | Must be parseable and in the past           |
| `date_of_expiry`  | Must be parseable and in the future         |
| `date_of_issue`   | Must be parseable and not in the future     |
| Document numbers  | Must match `[A-Z0-9<]{6,20}`               |
| `sex`             | Normalized to `M` or `F`                    |

Accepted date formats: `YYYY-MM-DD`, `DD.MM.YYYY`, `DD/MM/YYYY`, `DD-MM-YYYY`, `YYMMDD`. All dates are normalized to ISO `YYYY-MM-DD`.

Invalid values reduce field confidence and add warning flags.

### Confidence Scoring

File: `core/extract/confidence.py`

**Field-level confidence** = base OCR confidence adjusted by:
- Validation penalty: -0.25 for invalid values
- Heuristic penalty: `strong` (0), `medium` (-0.05), `weak` (-0.15)

**Overall confidence** = weighted average of field confidences using document-type critical field weights:

| Document | Critical Fields (highest weight)                                    |
|----------|---------------------------------------------------------------------|
| Passport | `passport_no` (3.0), `date_of_birth` (2.5), `date_of_expiry` (2.5), `personal_no` (2.0) |
| ID Card  | `personal_no` (3.0), `date_of_expiry` (2.5), `surname` (2.0), `name` (2.0), `card_no` (2.0) |

**Runtime policy:**
- Quality failure caps overall confidence to ≤ 0.5
- Overall confidence < 0.70 triggers `low_overall_confidence_manual_review` warning

### Configuration

File: `app/config.py` — centralized tunables:

| Group                  | Parameters                                                       |
|------------------------|------------------------------------------------------------------|
| `QualityThresholds`    | `min_width` (900), `min_height` (600), `min_laplacian_var` (80.0), `max_overexposed_ratio` (0.08) |
| `ConfidenceThresholds` | `low_overall` (0.70), `weak_field` (0.75)                       |
| `ProcessingConfig`     | `resize_width` (1400), `mrz_crop_ratio` (0.28), `debug_enabled` (env: `KYC_DEBUG_ENABLED`) |
| `critical_weights`     | Document-type-specific field importance weights                  |

---

## Training Scaffold (Phase B)

A minimal train/eval loop for a token-label KIE baseline. Currently a lexicon-based bootstrap reference — designed to be replaced with a deep KIE model.

**1. Export labeled tasks from Label Studio as JSON.**

**2. Prepare the token-level dataset:**

```bash
python training/kie/prepare_dataset.py --input labels.json --out data/train.jsonl
```

Converts Label Studio annotations (token + bounding box + label) into JSONL rows.

**3. Train the baseline model:**

```bash
python training/kie/train.py --train data/train.jsonl --model-out models/kie_baseline.json
```

Builds a `token → most_common_label` mapping with label priors. Intentionally simple, fast, and cheap.

**4. Evaluate on a held-out test set:**

```bash
python training/kie/eval.py --model models/kie_baseline.json --test data/test.jsonl
```

Reports:
- **Token exact match accuracy** — overall prediction correctness
- **Dangerous error rate** — mislabeling rate for critical fields (`personal_no`, `passport_no`, `date_of_birth`), aligned with KYC risk posture

---

## Tools & Utilities

### OCR Visualization

Draw OCR bounding boxes and recognized text on a document image for QA and troubleshooting:

```bash
python tools/visualize_ocr.py image.jpg --out overlay.jpg
```

### Batch Extraction

Run extraction on an entire folder of images and dump results to JSON:

```bash
python tools/sample_runner.py ./images --document-type passport --out results.json
```

---

## Security & Data Handling

### Production Runtime

- Images are processed **in memory only** — no save-to-disk operations in the API flow
- Optional `image_back` upload is consumed and discarded (not persisted)
- Only non-PII operational metadata is logged (latency, confidence, warning flags)
- Low-confidence outputs should be treated as manual-review candidates
- Extracted values should **never be auto-filled silently** — always require user confirmation

### Training Data

- Store training data only with explicit legal approval
- Encrypt at rest and restrict access
- Apply retention and deletion policies
- Maintain a fixed train/val/test split: 70 / 15 / 15

---

## File Reference Index

| File | Responsibility |
|------|----------------|
| `app/main.py` | API endpoints and full inference orchestration |
| `app/config.py` | Thresholds, scoring weights, and toggles |
| `app/schemas.py` | Pydantic API response contract |
| `core/preprocess/normalize.py` | Document normalization and perspective warp |
| `core/preprocess/quality.py` | Blur / glare / resolution quality gate |
| `core/ocr/paddle.py` | OCR abstraction and parser compatibility layer |
| `core/extract/passport_mrz.py` | MRZ parsing + passport extraction + visual overrides |
| `core/extract/idcard_rules.py` | Rule-based ID card field extraction |
| `core/extract/validators.py` | Field validation and normalization |
| `core/extract/confidence.py` | Field and overall confidence logic |
| `core/extract/utils.py` | Text, date, and anchor helper utilities |
| `training/kie/prepare_dataset.py` | Annotation export → training dataset rows |
| `training/kie/train.py` | Baseline model training |
| `training/kie/eval.py` | Baseline evaluation metrics |
| `tools/visualize_ocr.py` | OCR bounding box visual debug tool |
| `tools/sample_runner.py` | Batch folder extraction runner |
| `tests/test_passport_mrz.py` | MRZ check-digit and TD3 parsing unit tests |
| `tests/test_idcard_extract.py` | ID card rule extraction unit tests |
| `tests/test_validators.py` | Validator normalization unit tests |
| `datasets/README.md` | Data governance and privacy policy |
| `docker/Dockerfile` | Container build configuration |
| `docker/docker-compose.yml` | Docker orchestration |

---

## Roadmap

### Phase A — Rules + MRZ Baseline (Delivered)

- [x] Image preprocessing and quality gating
- [x] PaddleOCR integration with version compatibility
- [x] Passport MRZ-first extraction with check-digit validation
- [x] ID card rule-based extraction with positional anchors
- [x] Field validation and confidence scoring
- [x] REST API with structured response schema
- [x] In-memory processing for privacy compliance
- [x] Docker deployment support

### Phase B — Trainable KIE (In Progress)

- [x] Dataset preparation scripts (Label Studio → JSONL)
- [x] Baseline lexicon model trainer
- [x] Evaluation with critical field error tracking
- [ ] Integration of trained KIE model into runtime inference path
- [ ] Model versioning system

### Future Improvements

- [ ] Integration tests for `/extract` with fixed sample fixtures
- [ ] Benchmark script and dataset-backed accuracy dashboard
- [ ] Production-safe structured logging for latency, warnings, and confidence
- [ ] Expanded validation rules per legal document format requirements

---

## License

This project is proprietary. All rights reserved.
