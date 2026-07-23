import pandas as pd
import re

def audit_dataset():
    csv_path = "zixuan-annotation-sheet-phonemes.csv"
    print(f"Auditing {csv_path}...")
    df = pd.read_csv(csv_path)
    
    anomalies = []
    
    # 1. Check for missing or null values
    null_count = df['hypothesis_phonemes'].isnull().sum()
    if null_count > 0:
        anomalies.append(f"Found {null_count} rows with null/missing phonemes.")
        
    # 2. Check for empty strings
    empty_df = df[df['hypothesis_phonemes'].astype(str).str.strip() == ""]
    if len(empty_df) > 0:
        anomalies.append(f"Found {len(empty_df)} rows with empty phoneme strings.")
        
    # 3. Check for invalid characters in phonemes
    # Standard CMU phonemes contain only A-Z, stress digits 0, 1, 2, and spaces.
    invalid_char_pattern = re.compile(r'[^A-Z0-2\s]')
    invalid_char_rows = []
    
    # 4. Check for residual digits in hypothesis_norm that weren't normalized
    digit_pattern = re.compile(r'\d')
    residual_digit_rows = []
    
    for idx, row in df.iterrows():
        phon = str(row['hypothesis_phonemes'])
        hypo = str(row['hypothesis_norm'])
        
        # Check phoneme characters
        if invalid_char_pattern.search(phon):
            invalid_char_rows.append((idx, hypo, phon))
            
        # Check for un-normalized digits in raw source (excluding standard letters/spaces)
        # Note: we check if there are raw digits in the hypothesis_norm column
        if digit_pattern.search(hypo):
            residual_digit_rows.append((idx, hypo))
            
    if invalid_char_rows:
        anomalies.append(f"Found {len(invalid_char_rows)} rows with invalid characters in phoneme strings:")
        for idx, hypo, phon in invalid_char_rows[:5]:
            anomalies.append(f"  - Row {idx} | Hypo: '{hypo}' | Phonemes: '{phon}'")
        if len(invalid_char_rows) > 5:
            anomalies.append(f"  - ... and {len(invalid_char_rows) - 5} more.")
            
    if residual_digit_rows:
        anomalies.append(f"Found {len(residual_digit_rows)} rows with un-normalized digits in hypothesis_norm:")
        for idx, hypo in residual_digit_rows[:5]:
            anomalies.append(f"  - Row {idx} | Hypo: '{hypo}'")
        if len(residual_digit_rows) > 5:
            anomalies.append(f"  - ... and {len(residual_digit_rows) - 5} more.")
            
    # Print results
    print("\n" + "="*50)
    print("AUDIT RESULTS SUMMARY")
    print("="*50)
    if not anomalies:
        print("SUCCESS: The phonetic dataset is clean and verified.")
        print(f"Total rows checked: {len(df)}")
    else:
        print(f"Warning: Found {len(anomalies)} type(s) of anomalies:")
        for anomaly in anomalies:
            print(anomaly)
    print("="*50)

if __name__ == "__main__":
    audit_dataset()
