# Guide: Running Direct Inference in Google Colab (No Merge Required)

Follow these steps in a **Google Colab notebook** (T4 GPU runtime: `Runtime` -> `Change runtime type` -> `T4 GPU`) to run inference using your fine-tuned model and download the results instantly.

---

### Step 1: Install Required Libraries
Run this cell to install HuggingFace libraries, bitsandbytes (for 8-bit loading), and editdistance (for WER evaluation):

```bash
!pip install -q transformers peft accelerate bitsandbytes editdistance
```

---

### Step 2: Authenticate with Hugging Face
Because `meta-llama/Llama-3.1-8B` is a gated model, you must log in to Hugging Face. Run this cell and enter your Hugging Face Access Token when prompted:

```python
from huggingface_hub import notebook_login
notebook_login()
```

---

### Step 3: Upload your Test Data
1. In the left panel of Google Colab, click the **Files** icon.
2. Upload your test JSON file (e.g., `sample_test.json` from the `SAP-Hypo5` folder).

---

### Step 4: Clone the Repository or Run the Inference Script
You can clone the repo and run the inference script directly:

```bash
# Clone the repository
!git clone https://github.com/xiuwenz2/SAP-Hypo5.git

# Run the inference script on the GPU using 8-bit quantization
!python3 SAP-Hypo5/inference.py \
  --base_model "meta-llama/Llama-3.1-8B" \
  --ckpt_path "xiuwenz2/Llama-3.1-8B-ft-SAP-Hypo5" \
  --test_data_path "./sample_test.json" \
  --out_dir "./outputs" \
  --split "pilot_results"
```
*This loads the base Llama 3.1 8B model in 8-bit (~8GB VRAM), applies the LoRA adapter at runtime, runs the evaluation, and saves the output in `./outputs/pilot_results.json`.*

---

### Step 5: Download the Output JSON
Download the lightweight output JSON file directly to your Mac:

```python
from google.colab import files
files.download('./outputs/pilot_results.json')
```

---

### Step 6: Evaluate Locally on your Mac
Once `pilot_results.json` is downloaded, move it to your workspace's `SAP-Hypo5/outputs/` directory and run the local evaluation script:

```bash
./evaluate.sh outputs/pilot_results.json
```
