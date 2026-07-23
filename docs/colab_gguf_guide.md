# Guide: Merging and Converting Llama 3.1 SAP-Hypo5 to GGUF for Ollama

Follow these instructions in a **Google Colab notebook** (select a GPU runtime: `Runtime` -> `Change runtime type` -> `T4 GPU`) to merge the LoRA weights and download the Mac-compatible model file.

---

### Step 1: Install Required Libraries
Run this cell in Google Colab to install HuggingFace libraries, set up dependencies, and upgrade protobuf (to avoid version conflict errors):

```bash
!pip install -q transformers peft torch accelerate huggingface_hub
!pip install -U protobuf
```

---

### Step 2: Upload `merge_lora.py` and Run the Merge
1. In the left panel of Google Colab, click the **Files** icon and upload the `merge_lora.py` file from your local computer.
2. Run this command to start the merge. Replace `YOUR_HF_TOKEN` with your personal Hugging Face Write Token:

```bash
!python3 merge_lora.py --token "YOUR_HF_TOKEN" --out "./merged_llama_sap"
```
*This downloads the base 16GB model, overlays the LoRA weights, and saves the combined model into the `./merged_llama_sap` directory.*

---

### Step 3: Install & Compile `llama.cpp` for GGUF Conversion
Now, clone and compile the official `llama.cpp` toolset inside Colab. 

*Note: The llama.cpp project recently replaced the old `Makefile` system with `CMake`.*

```bash
# Clone the repository
!git clone https://github.com/ggerganov/llama.cpp.git

# Install Python requirements for llama.cpp conversion scripts
!pip install -r llama.cpp/requirements.txt

# Configure and build using CMake
!cmake -B llama.cpp/build -S llama.cpp
!cmake --build llama.cpp/build --config Release -j
```

---

### Step 4: Convert PyTorch weights to GGUF Format
Convert your merged model directory into the standard `.gguf` file format:

```bash
# llama.cpp's HF conversion script is located in the root folder
!python3 llama.cpp/convert_hf_to_gguf.py ./merged_llama_sap \
  --outfile ./llama_sap_f16.gguf \
  --outtype f16
```

---

### Step 5: Quantize the Model to 4-bit (Compress to 4.7 GB)
Compress the 16GB GGUF file to a 4-bit representation (Q4_K_M) so it runs smoothly on your 16GB M1 Mac.

*Note: Since we built using CMake, the compiled binaries are located in the `llama.cpp/build/bin/` folder.*

```bash
!./llama.cpp/build/bin/llama-quantize ./llama_sap_f16.gguf ./llama_sap_q4.gguf Q4_K_M
```
*This creates `llama_sap_q4.gguf` which is only about 4.7 GB.*

---

### Step 6: Download the GGUF file to your Mac
Download the quantized model from Colab to your local computer:

```python
from google.colab import files
files.download('./llama_sap_q4.gguf')
```

---

### Step 7: Import into local Ollama on your Mac
Once the file `llama_sap_q4.gguf` has downloaded to your local Mac:

1. Move the file into your project folder.
2. Create a file named `Modelfile` (no extension) in the same folder with the following contents:
   ```dockerfile
   FROM ./llama_sap_q4.gguf
   TEMPLATE "{{ if .System }}<|start_header_id|>system<|end_header_id|>

   {{ .System }}<|eot_id|>{{ end }}{{ if .Prompt }}<|start_header_id|>user<|end_header_id|>

   {{ .Prompt }}<|eot_id|>{{ end }}<|start_header_id|>assistant<|end_header_id|>

   {{ .Response }}<|eot_id|>"
   PARAMETER stop "<|start_header_id|>"
   PARAMETER stop "<|end_header_id|>"
   PARAMETER stop "<|eot_id|>"
   PARAMETER stop "<|reserved_special_token_"
   ```
3. Open your Mac terminal and create the local Ollama model:
   ```bash
   ollama create sap-llama -f Modelfile
   ```
4. Test the model to make sure it works:
   ```bash
   ollama run sap-llama "Below is the best-hypotheses transcribed from speech recognition system. Please try to revise it and write the response for the true transcription.\n\n### Best-hypothesis:\nwake me up at 6.45 every day\n\n### Response:\n"
   ```
