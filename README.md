# BlockFraud 🛡️

**BlockFraud** is an advanced, multimodal fraud detection platform that integrates modern web technologies, machine learning, and blockchain for securely verifying and storing digital claims. It uses an adaptive ML pipeline evaluating both structured transaction data and unstructured document images, cross-verified with an immutable blockchain registry.

---

## 🏗️ Project Architecture & Tech Stack

### 1. Frontend (`/block-fraud`)
The user interface is built for performance, aesthetics, and rich user experience. It provides separate dashboard experiences for Users (to submit claims) and Admins (to review AI insights & blockchain records).

- **Framework**: [React 18](https://reactjs.org/) powered by [Vite](https://vitejs.dev/) with SWC compiler.
- **Language**: TypeScript throughout the codebase.
- **Styling**: [Tailwind CSS](https://tailwindcss.com/) for utility-based styling, combined with [Shadcn UI](https://ui.shadcn.com/) / [Radix UI](https://www.radix-ui.com/) primitives for accessible interactive components (Dialogs, Accords, Dropdowns, etc.).
- **Data & State Management**: [TanStack React Query](https://tanstack.com/query/latest) for robust async data fetching and state syncing with the backend. 
- **Forms & Validation**: [React Hook Form](https://react-hook-form.com/) combined with [Zod](https://zod.dev/) schema validations.
- **Graphics & Recharts**: [Recharts](https://recharts.org/) for data dashboarding, and [Three.js](https://threejs.org/) / React-Three-Fiber for subtle 3D interactions.
- **Icons & Add-ons**: `lucide-react`, `date-fns` for timestamps, and framer-motion/tailwind-animate for seamless micro-interactions.

### 2. Backend API (`/backend`)
The high-performance API serving frontend requests, coordinating model inference, and handling blockchain transactions.

- **Framework**: [FastAPI](https://fastapi.tiangolo.com/) (Python-based).
- **Database**: [MongoDB](https://www.mongodb.com/) using the `motor` asynchronous driver.
- **Data Handling**: `pydantic` v2 for strictly typed schemas and request/response payloads.
- **Authentication**: JWT-based auth via `python-jose` and `bcrypt` for secure password hashing.
- **Server**: `uvicorn` ASGI server.
- **Capabilities**: Features dedicated routes for `/api/auth` and `/api/claims/`. On application startup, the ML models are pre-loaded into memory to provide rapid fraud-scoring inferences.

### 3. Machine Learning System (`/ml_traning/Model-Final-`)
A robust multimodal AI pipeline that cross-references different modalities of a claim to generate a final fraud probability. 

- **Tabular Model**: Processes structured user and transaction metadata (time, amount, locations) utilizing **XGBoost / LightGBM** to output a baseline tabular fraud probability (`P_tab`).
- **Vision Model**: Employs a **ResNet18 CNN (Convolutional Neural Network)** via PyTorch. It scans uploaded document images, receipts, and user photos to output a visual fraud probability (`P_vis`).
- **Fusion Model (Stacking)**: A Logistic Regression meta-model that dynamically combines `P_tab` and `P_vis`, applying business logic to block transactions over a configurable threshold (e.g., > 95% fraud probability).
- **Pipeline Setup**: Capable of hyperparameter optimization, threshold stability testing, model calibration, and saving weights to `.pkl`/`.pth` artifacts for production inference.

### 4. Blockchain Integrity Registry (`/backend/contracts`)
To ensure verifiable trust, claims are anchored on-chain using smart contracts.

- **Environment**: Local Ethereum network via **Ganache**.
- **Smart Contract**: `ClaimRegistry.sol` deployed using `solcx` (Solidity `^0.8.0`).
- **Logic**: Securely stores SHA-256 hashes of submitted claims referenced by an immutable `claimId`. If details are modified post-submission, the recomputed frontend hash will simply fail to match the on-chain registry hash.
- **Backend Bridging**: `Web3.py` connects the FastAPI services to the local RPC provider, automating contract interaction to append hashes or query the blockchain. `deploy_contract.py` automatically sets up the environment and writes the Contract ABI back into the Python app context.

---

## 🚀 Steps to Run the Project Locally

Follow these precise steps to get all components of the platform running parallel to each other.

### Prerequisites:
- **Node.js** (v18+) and **Bun** (or `npm`)
- **Python** (v3.8 - v3.11 for ML stability)
- **MongoDB**: A running local instance on `localhost:27017`
- **Ganache**: Installed CLI or UI for the local blockchain.

### Step 1: Initialize the Blockchain Registry
1. Open Ganache and start a quick workspace. Note the RPC Server address (usually `HTTP://127.0.0.1:7545`).
2. Open your terminal, go to the backend folder:
   ```bash
   cd backend
   ```
3. Update `backend/.env` to reflect your Ganache Private Key.
4. Deploy the Smart Contract:
   ```bash
   python deploy_contract.py
   ```
   *Note: This command generates `app/utils/contract_info.json` enabling the backend to natively call the contract, and it prints the new Contract Address.*
5. Copy the generated Contract Address and place it inside `backend/.env` as `CONTRACT_ADDRESS=...`.

### Step 2: Start the FastAPI Backend
1. Ensure your MongoDB instance is running (the default URL in `.env` looks for `mongodb://localhost:27017/auth_db`).
2. While still in the `backend/` directory, set up an isolated sandbox:
   ```bash
   python -m venv venv
   source venv/Scripts/activate   # On Windows
   # source venv/bin/activate       # On Mac/Linux
   ```
3. Install the API prerequisites:
   ```bash
   pip install -r requirements.txt
   ```
4. Start the live-reload Uvicorn server:
   ```bash
   uvicorn app.main:app --reload
   ```
   *The backend should now be running on `http://localhost:8000`. It will attempt to load the ML prediction models to memory on startup.*

### Step 3: Run the React Frontend
1. Open a new, separate terminal and navigate into the UI directory:
   ```bash
   cd block-fraud
   ```
2. Install the necessary NPM packages (preferably with Bun, due to `bun.lockb` presence):
   ```bash
   bun install   # or `npm install`
   ```
3. Launch the Vite development server:
   ```bash
   bun run dev   # or `npm run dev`
   ```
4. Open your browser and navigate to `http://localhost:5173`. 
   
### Step 4: Retraining Models (Optional / Maintenance)
If you require custom parameter tuning or want to feed alternative data to the fraud system:
1. Navigate to `ml_traning/Model-Final-/`.
2. Format your features and place them in `data/tabular_dataset.csv` and receipts in `data/images_dataset/`.
3. Train Tabular Data: `python src/biai_fraud/tabular/train_tabular_modern.py`
4. Train Vision Data: `python src/biai_fraud/vision/train_cnn.py`
5. Process the Fusion threshold: `python src/biai_fraud/fusion/train_fusion.py`
6. Output `.pkl` and `.pth` artifacts will deposit respectively to the local artifact folder for FastAPI to pick up.

---

### Additional Notes:
- To login to an Admin account, use the credentials specified in the backend `.env` file (Default: `admin@blockfraud.com` // `admin123`).
- For debugging DB insertion rules locally, utilize the `debug_db.py` scripts found in the project root.
