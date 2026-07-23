import json
import re
import editdistance
import numpy as np
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
from bert_score import score as bert_score

g2p_engine = None

def get_g2p_engine():
    global g2p_engine
    if g2p_engine is None:
        import nltk
        nltk.download('averaged_perceptron_tagger', quiet=True)
        nltk.download('averaged_perceptron_tagger_eng', quiet=True)
        nltk.download('cmudict', quiet=True)
        from g2p_en import G2p
        g2p_engine = G2p()
    return g2p_engine

def calculate_phon_sim(pred_text, ref_text):
    g2p = get_g2p_engine()
    pred_phon = [p for p in g2p(pred_text) if p.strip()]
    ref_phon = [p for p in g2p(ref_text) if p.strip()]
    if not ref_phon:
        return 0.0 if not pred_phon else 1.0
    dist = editdistance.eval(pred_phon, ref_phon)
    return max(0.0, 1.0 - (dist / max(len(pred_phon), len(ref_phon))))

def main():
    import argparse
    ap = argparse.ArgumentParser(description="Offline SemScore (NLI + BERTScore + Phonetic) on saved predictions.")
    ap.add_argument("--predictions", default="data/val_predictions.json",
                    help="input JSON written by evaluate.py")
    args = ap.parse_args()

    predictions_path = args.predictions
    nli_model_name = "ynie/roberta-large-snli_mnli_fever_anli_R1_R2_R3-nli"
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Reading predictions from {predictions_path}...")
    with open(predictions_path, "r", encoding="utf-8") as f:
        results = json.load(f)

    if not results:
        print(f"Error: {predictions_path} is empty or invalid.")
        return

    print(f"Loaded {len(results)} samples. Running batched evaluation on {device.upper()}...")

    print("Loading NLI Model...")
    nli_tok = AutoTokenizer.from_pretrained(nli_model_name)
    nli_model = AutoModelForSequenceClassification.from_pretrained(nli_model_name, num_labels=3).to(device)
    nli_model.eval()

    # Monkey-patch Roberta Tokenizers for bert-score compatibility
    from transformers import RobertaTokenizer, RobertaTokenizerFast
    def _patched_build_inputs_with_special_tokens(self, token_ids_0, token_ids_1=None):
        bos = self.bos_token_id if self.bos_token_id is not None else 0
        eos = self.eos_token_id if self.eos_token_id is not None else 2
        if token_ids_1 is None:
            return [bos] + token_ids_0 + [eos]
        return [bos] + token_ids_0 + [eos] + [eos] + token_ids_1 + [eos]

    if not hasattr(RobertaTokenizer, "build_inputs_with_special_tokens"):
        RobertaTokenizer.build_inputs_with_special_tokens = _patched_build_inputs_with_special_tokens
    if not hasattr(RobertaTokenizerFast, "build_inputs_with_special_tokens"):
        RobertaTokenizerFast.build_inputs_with_special_tokens = _patched_build_inputs_with_special_tokens

    refs = [r["ground_truth"] for r in results]
    hyps = [r["hypothesis"] for r in results]
    preds = [r["prediction"] for r in results]

    print("Computing batched BERTScore...")
    BERT_MIN, BERT_MAX = -0.1180, 1.0
    _, _, f1_before = bert_score(hyps, refs, lang="en", rescale_with_baseline=True, device=device, batch_size=32)
    _, _, f1_after = bert_score(preds, refs, lang="en", rescale_with_baseline=True, device=device, batch_size=32)

    bert_before_scores = [max(0.0, min(1.0, (val.item() - BERT_MIN) / (BERT_MAX - BERT_MIN))) for val in f1_before]
    bert_after_scores = [max(0.0, min(1.0, (val.item() - BERT_MIN) / (BERT_MAX - BERT_MIN))) for val in f1_after]

    print("Computing batched NLI Entailment Scores...")
    NLI_MIN, NLI_MAX = 0.0028752246871590614, 0.9661698341369629

    @torch.no_grad()
    def compute_nli_batch(ref_list, hyp_list, batch_size=32):
        nli_scores = []
        for i in range(0, len(ref_list), batch_size):
            b_refs = ref_list[i:i+batch_size]
            b_hyps = hyp_list[i:i+batch_size]

            inputs_rh = nli_tok(b_refs, b_hyps, padding=True, return_tensors="pt").to(device)
            inputs_hr = nli_tok(b_hyps, b_refs, padding=True, return_tensors="pt").to(device)

            prob_rh = torch.softmax(nli_model(**inputs_rh).logits, dim=1)[:, 0]
            prob_hr = torch.softmax(nli_model(**inputs_hr).logits, dim=1)[:, 0]

            raw_nli = (prob_rh + prob_hr) / 2.0
            norm_nli = torch.clamp((raw_nli - NLI_MIN) / (NLI_MAX - NLI_MIN), 0.0, 1.0)
            nli_scores.extend(norm_nli.cpu().tolist())
        return nli_scores

    nli_before_scores = compute_nli_batch(refs, hyps)
    nli_after_scores = compute_nli_batch(refs, preds)

    print("Computing Phonetic Similarities and final SemScores...")
    sem_before_list = []
    sem_after_list = []

    for i, r in enumerate(results):
        ref = refs[i]
        hyp = hyps[i]
        pred = preds[i]

        phon_sim_before = calculate_phon_sim(hyp, ref)
        phon_sim_after = calculate_phon_sim(pred, ref)

        nli_b = nli_before_scores[i]
        bert_b = bert_before_scores[i]
        sem_b = 0.40 * nli_b + 0.28 * bert_b + 0.32 * phon_sim_before

        nli_a = nli_after_scores[i]
        bert_a = bert_after_scores[i]
        sem_a = 0.40 * nli_a + 0.28 * bert_a + 0.32 * phon_sim_after

        r["semscore_before"] = sem_b
        r["semscore_after"] = sem_a
        r["phon_sim_before"] = phon_sim_before
        r["phon_sim_after"] = phon_sim_after
        r["bert_score_before"] = bert_b
        r["bert_score_after"] = bert_a
        r["nli_score_before"] = nli_b
        r["nli_score_after"] = nli_a

        sem_before_list.append(sem_b)
        sem_after_list.append(sem_a)

    with open(predictions_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Updated predictions with SemScore saved to {predictions_path}")

    mean_sem_before = np.mean(sem_before_list)
    mean_sem_after = np.mean(sem_after_list)
    print("\n" + "="*80)
    print("Offline SemScore Results Summary:")
    print(f"  Average SemScore Before:  {mean_sem_before:.4f}")
    print(f"  Average SemScore After:   {mean_sem_after:.4f}")
    if mean_sem_before > 0:
        imp = (mean_sem_after - mean_sem_before) / mean_sem_before * 100
        print(f"  SemScore Relative Improvement: {imp:.2f}%")
    print("="*80)

if __name__ == "__main__":
    main()
