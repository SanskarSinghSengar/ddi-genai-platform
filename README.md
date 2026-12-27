# Deep Pharma Multimodal Intelligence (DDI) Platform

### An AI-powered research platform for Drug–Drug Interaction Prediction using Molecular Representations, Siamese Networks, and Multimodal Deep Learning.

<p align="center">

**Deep Learning · Computational Pharmacology · Drug Interaction Prediction · Multimodal AI**

</p>

---

## Overview

Drug–Drug Interactions (DDIs) represent an important challenge in computational pharmacology and clinical decision support. When multiple drugs are administered together, their interactions may alter therapeutic effectiveness, introduce adverse effects, or increase the risk of serious complications.

**Deep Pharma Multimodal Intelligence (DDI)** is a research-oriented AI platform designed to investigate drug–drug interaction prediction through molecular representations, pharmacological information, and deep learning architectures.

The project explores how complementary molecular and textual representations can be combined to learn meaningful relationships between drug pairs.

It integrates a Siamese multitask learning architecture, a separate multimodal model pathway, molecular feature engineering, and a full-stack application built with FastAPI and React.

The platform provides an integrated environment for drug interaction prediction, regimen analysis, evidence retrieval, and model-assisted explanations.

## Key Features

- **Molecular Feature Engineering:** Drug representations using Morgan fingerprints, MACCS keys, and RDKit molecular descriptors.
- **Siamese Neural Architecture:** Shared drug representations and symmetric drug-pair learning.
- **Multimodal Learning:** Integration of molecular and pharmacological text features.
- **Interaction Severity Prediction:** Classification of drug-pair interaction severity.
- **Side-Effect Prediction:** Multitask prediction of interaction-associated side effects.
- **PRR Estimation:** Predictive reporting ratio outputs through the Siamese inference pathway.
- **Regimen Analysis:** Prediction capabilities for multi-drug regimens.
- **Explainability:** Attribution and similarity-based analysis to support model interpretation.
- **Evidence Retrieval:** Dataset-derived pharmacological text retrieval.
- **Full-Stack Application:** Interactive React frontend backed by FastAPI services.

*Feature availability and outputs depend on the selected model pathway and its required artifacts.*

## System Architecture

The platform follows a modular architecture connecting the user interface, API services, molecular feature extraction, model inference, and prediction outputs.

```mermaid
flowchart TD
    A[User / Researcher] --> B[React Frontend]
    B --> C[FastAPI Backend]

    C --> D[Input Validation]
    D --> E[Drug Representation]

    E --> F[Molecular Features]
    E --> G[Pharmacological Text Features]

    F --> H[Morgan Fingerprints]
    F --> I[MACCS Keys]
    F --> J[RDKit Descriptors]

    G --> K[TF-IDF / SVD]
    G --> L[CYP-related Pair Features]

    H --> M[Siamese Model]
    I --> M
    J --> M
    K --> N[Multimodal Model Path]
    L --> M

    M --> O[Prediction Outputs]
    N --> O

    O --> P[Severity / Side Effects / PRR]
    O --> Q[Evidence and Explanations]

    P --> R[Frontend Results]
    Q --> R
```

## Model Architecture and Methodology

The project explores two complementary model pathways.

### 1. Siamese Multitask Learning Architecture

The Siamese architecture learns representations for individual drugs through shared drug encoders.

Rather than treating a drug pair as two unrelated inputs, the architecture learns drug-level representations and combines them into a pair-level representation.

The implementation includes:

- Shared drug encoding.
- Molecular feature integration.
- Symmetric drug-pair representation.
- Multitask prediction outputs.
- Attribution and similarity analysis.

The Siamese inference pathway supports severity classification, side-effect predictions, and PRR outputs.

### 2. Multimodal Learning Architecture

A separate multimodal model pathway investigates the integration of different information sources.

The feature engineering pipeline includes:

| Feature representation | Purpose |
|---|---|
| Morgan Fingerprints | Molecular substructure representation |
| MACCS Keys | Structural key-based representation |
| RDKit Descriptors | Molecular physicochemical descriptors |
| TF-IDF | Pharmacological text representation |
| SVD | Dimensionality reduction of text features |
| CYP-related Features | Drug-pair pharmacological interaction information |

The objective is to explore how structural and pharmacological information can complement each other in drug interaction prediction.

### 3. Drug-Pair Learning

The platform uses drug-pair representations to model relationships between two interacting compounds.

The implementation includes a symmetric pair representation, supporting consistent drug-pair processing.

### 4. Multitask Prediction

The Siamese inference pathway supports multiple prediction objectives:

- Interaction severity classification.
- Side-effect prediction.
- PRR estimation.

These outputs provide complementary perspectives on potential drug interaction patterns.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python, JavaScript |
| Deep Learning | PyTorch |
| Machine Learning | Scikit-learn |
| Molecular Processing | RDKit |
| Text Processing | TF-IDF, SVD |
| Backend | FastAPI, Uvicorn |
| Frontend | React 19, Vite |
| Data Processing | NumPy, Pandas, SciPy |
| Development | VS Code, Git, Jupyter Notebook |

## Application Modules

The frontend provides multiple interfaces for interacting with the platform.

| Module | Description |
|---|---|
| Research | Research-oriented interaction analysis |
| Regimen | Multi-drug regimen analysis |
| Discovery | Drug discovery interface |
| Consumer | User-facing interaction functionality |
| Label Check | Drug label checking interface |
| Drug Picker | Drug selection interface |

The backend exposes services for:

- Health and model information.
- Drug and medicine search.
- Drug interaction prediction.
- Regimen prediction.
- Evidence retrieval.
- Model-assisted explanations.
- Research overview.
- Discovery functionality.

The exact available outputs depend on the selected inference pathway and loaded artifacts.

## Screenshots and Application Preview

Screenshots of the actual running application will be added manually.

Create a `screenshots/` directory in the project root and place the captured images there.

Suggested organization:

| Screenshot | Description |
|---|---|
| `01-dashboard.png` | Main application dashboard |
| `02-research.png` | Research interface |
| `03-drug-picker.png` | Drug selection interface |
| `04-prediction.png` | Interaction prediction results |
| `05-regimen.png` | Regimen analysis |
| `06-explanation.png` | Evidence and explanation interface |
| `07-api-docs.png` | FastAPI Swagger documentation |
| `08-architecture.png` | Model architecture |

Once the images are added, embed them using:

```markdown
![Application Dashboard](screenshots/01-dashboard.png)

![Drug Interaction Prediction](screenshots/04-prediction.png)

![API Documentation](screenshots/07-api-docs.png)
```

Only genuine application screenshots and verified outputs should be included.

## Project Structure

The following is a logical overview of the main project components. Refer to the actual repository tree for the complete file structure.

```text
ddi-final/
│
├── configs/
│   └── Application configurations
│
├── data/
│   ├── raw/
│   └── Processed data and feature resources
│
├── artifacts/
│   └── Local model and preprocessing artifacts
│
├── frontend/
│   ├── src/
│   ├── public/
│   ├── package.json
│   └── vite.config.*
│
├── src/
│   └── ddi_platform/
│       ├── api.py
│       ├── Model and inference modules
│       ├── Feature extraction modules
│       └── Supporting services
│
├── scripts/
│   ├── Training scripts
│   ├── Evaluation scripts
│   └── Prediction utilities
│
├── audit/
│   └── Research and architecture audits
│
├── docs/
│   └── Project documentation
│
├── screenshots/
│   └── Application screenshots
│
├── tests/
│   └── Automated tests
│
├── .env.example
├── .gitignore
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Installation and Setup

### Prerequisites

- Python 3.11
- Node.js and npm
- Conda or another Python environment manager
- Git

### 1. Clone the repository

```bash
git clone https://github.com/SanskarSinghSengar/deep-pharma-multimodal-intelligence.git

cd deep-pharma-multimodal-intelligence
```

### 2. Set up the Python environment

```powershell
conda create -n ddi_ai python=3.11 -y

conda activate ddi_ai
```

### 3. Install Python dependencies

```powershell
python -m pip install --upgrade pip

pip install -r requirements.txt
```

### 4. Configure environment variables

Create a local `.env` file using `.env.example` as a reference.

Add the required configuration values according to the actual application setup.

Never commit `.env` or private credentials.

### 5. Start the backend

From the project root:

```powershell
$env:PYTHONPATH="$PWD\src"

$env:DDI_DEVICE="auto"

python -m uvicorn ddi_platform.api:app --app-dir src --host 127.0.0.1 --port 8000
```

The backend will be available at:

**API:** http://127.0.0.1:8000

**Swagger Documentation:** http://127.0.0.1:8000/docs

### 6. Start the frontend

Open another terminal:

```powershell
cd frontend

npm install

npm run dev
```

The frontend will be available at:

**http://localhost:5173**

Keep the backend and frontend terminals running simultaneously.

### 7. Production frontend build

From the frontend directory:

```bash
npm run build
```

## Model Training and Evaluation

The project includes scripts for model training, evaluation, baseline experimentation, device checks, and prediction.

The research pipeline explores:

- Molecular feature extraction.
- Drug-level representation learning.
- Drug-pair feature construction.
- Siamese multitask learning.
- Multimodal feature integration.
- Model evaluation and prediction.

Refer to the actual scripts and their argument definitions before running training or evaluation.

Model training can require significant computational resources and access to the authorized dataset and preprocessing artifacts.

## Evaluation and Research Considerations

The project includes existing evaluation and audit reports.

Saved grouped five-fold out-of-fold metrics are documented in the project's research artifacts.

These metrics should be interpreted as validation results, not independent test-set performance.

An architecture audit also documents an inner-validation leakage concern in one research-upgrade feature construction path.

This limitation is important when interpreting the corresponding experimental results.

The project therefore distinguishes between:

- Implemented model functionality.
- Existing validation results.
- Experimental research pathways.
- Known methodological limitations.

Further leakage-safe evaluation and independent validation remain important areas of research.

## Data and Model Artifacts

The project uses drug-related training and test data for model development and evaluation.

Raw datasets, competition files, private mappings, and restricted resources are intentionally excluded from the public repository.

Required model checkpoints and preprocessing bundles may also be excluded because of their size and unresolved redistribution permissions.

Users must obtain authorized data and model artifacts separately or reproduce them using the documented pipeline.

**Do not distribute restricted competition datasets or private model artifacts.**

## Limitations

- Prediction quality depends on the selected model and available molecular and pharmacological information.
- Model outputs are computational predictions, not confirmed clinical outcomes.
- Dataset-derived evidence retrieval should not be interpreted as independently verified external clinical evidence.
- LLM-generated explanations, where enabled, are optional and should not be treated as authoritative medical guidance.
- Certain research pathways require further leakage-safe validation.
- Reproduction depends on obtaining compatible datasets and model artifacts.

**This project is intended for research and educational purposes. It is not a clinical decision-making system and should not replace professional medical judgment.**

## Future Work

Potential directions for further development include:

- More extensive leakage-safe evaluation.
- Improved molecular graph representation learning.
- Expanded multimodal feature fusion.
- Better model calibration and uncertainty estimation.
- More comprehensive external validation.
- Enhanced explainability and evidence verification.
- Improved deployment and inference efficiency.

## Research Context

This project investigates the application of multimodal machine learning and Siamese representation learning to computational drug–drug interaction prediction.

It aims to explore how molecular structure and pharmacological information can be combined to support more informative drug-pair prediction systems.

## Author

**Sanskar Sengar**

Generative AI Engineer | LLM & Applied Machine Learning

B.Tech, Computer Science and Engineering  
Specialization in Artificial Intelligence  
Bennett University

- GitHub: [SanskarSinghSengar](https://github.com/SanskarSinghSengar)
- LinkedIn: [Sanskar Sengar](https://linkedin.com/in/sanskar-singh-sengar-04485a238)
- Portfolio: [sanskarsengar.lovable.app](https://sanskarsengar.lovable.app)

## Acknowledgements

This project builds upon open-source machine learning, deep learning, molecular processing, and web development technologies.

Acknowledgements and dataset citations should be added according to the actual sources, licenses, and research contributions used in the project.

---

<p align="center">

**Deep Pharma Multimodal Intelligence**

*Exploring the intersection of molecular science and artificial intelligence.*

</p>
