"""
Script untuk mengkonversi ground truth format (custom) ke format RTTM standar.
Format RTTM dibutuhkan untuk evaluasi Diarization Error Rate (DER).

Input format:
[SPEAKER_XX] (MM:SS - MM:SS)
Teks transkripsi...

Output format (RTTM):
SPEAKER file_id 1 start_time duration <NA> <NA> speaker_id <NA> <NA>
"""

import sys
import re
from pathlib import Path

def time_to_seconds(time_str):
    """Convert MM:SS or HH:MM:SS to seconds (float)."""
    parts = time_str.split(":")
    if len(parts) == 2:
        m, s = parts
        return float(m) * 60 + float(s)
    elif len(parts) == 3:
        h, m, s = parts
        return float(h) * 3600 + float(m) * 60 + float(s)
    return 0.0

def convert_gt_to_rttm(gt_path, rttm_path, file_id):
    """Convert a single GT file to RTTM."""
    content = gt_path.read_text(encoding="utf-8")
    lines = content.strip().split("\n")
    
    header_pattern = re.compile(r"\[(\w+)\]\s*\((\d+:\d+)\s*-\s*(\d+:\d+)\)")
    
    rttm_lines = []
    
    for line in lines:
        line = line.strip()
        if not line:
            continue
            
        match = header_pattern.match(line)
        if match:
            speaker_id = match.group(1)
            start_str = match.group(2)
            end_str = match.group(3)
            
            start_sec = time_to_seconds(start_str)
            end_sec = time_to_seconds(end_str)
            duration = end_sec - start_sec
            
            # Prevent negative duration or 0 duration
            if duration <= 0:
                duration = 0.1
                
            safe_file_id = file_id.replace(" ", "_")
            rttm_line = f"SPEAKER {safe_file_id} 1 {start_sec:.3f} {duration:.3f} <NA> <NA> {speaker_id} <NA> <NA>"
            rttm_lines.append(rttm_line)
            
    rttm_path.write_text("\n".join(rttm_lines) + "\n", encoding="utf-8")
    print(f"✅ Converted {gt_path.name} to {rttm_path.name} ({len(rttm_lines)} segments)")

def main():
    project_root = Path(__file__).resolve().parent.parent
    transcripts_dir = project_root / "data" / "transcripts"
    
    # Mapping untuk mencari file_id yang sesuai
    # (Jalin-AFO) 32.33-Meeting-ID -> GT 32.33 (Cleaned).txt
    # (Jalin-ITO) 1.30.37-Meeting-ID -> GT 1.30.37 (Cleaned).txt
    
    mapping = {
        "GT 32.33 (Cleaned).txt": "(Jalin-AFO) 32.33-Meeting-ID",
        "GT 1.30.37 (Cleaned).txt": "(Jalin-ITO) 1.30.37-Meeting-ID"
    }
    
    for gt_filename, file_id in mapping.items():
        gt_path = transcripts_dir / gt_filename
        if gt_path.exists():
            rttm_filename = gt_filename.replace(".txt", ".rttm")
            rttm_path = transcripts_dir / rttm_filename
            convert_gt_to_rttm(gt_path, rttm_path, file_id)
        else:
            print(f"⚠️  File {gt_filename} tidak ditemukan.")

if __name__ == "__main__":
    main()
