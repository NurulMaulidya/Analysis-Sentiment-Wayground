from __future__ import annotations
"""Run only the final-model visualizations from the canonical visualization module."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.experiments.viz_final_results import load_dataset, render_final_model_visualizations

def main():
    print("="*80); print("VISUALISASI FINAL MODEL - WAYGROUND"); print("="*80)
    df=load_dataset(); metrics=render_final_model_visualizations(df)
    print("[PASS] Final model visualizations selesai")
    print("[METRICS]", {k: round(v,4) for k,v in metrics.items()})

if __name__=="__main__": main()
