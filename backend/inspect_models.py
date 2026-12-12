import json

print("\n=== SAVED MODEL FAMILIES IN REGISTRY ===")
for m in ['secom-baseline-7d1448b7', 'secom-lr-7d1448b7', 'secom-rf-7d1448b7', 'secom-hgb-7d1448b7']:
    with open(f'backend/artifacts/models/{m}/manifest.json') as f:
        meta = json.load(f)
    with open(f'backend/artifacts/models/{m}/evaluation.json') as f:
        ev = json.load(f)
    prec = ev.get('metrics', {}).get('precision')
    prec_str = f"{prec:.3f}" if prec is not None else "N/A"
    print(f"\nModel: {meta.get('label')} ({m})")
    print(f"  Family: {meta.get('family')}")
    print(f"  Hyperparameters: {meta.get('hyperparameters')}")
    print(f"  Hold-out Accuracy: {ev.get('accuracy', 0):.3f}")
    print(f"  Hold-out Recall: {ev.get('metrics', {}).get('recall', 0):.3f}")
    print(f"  Hold-out Precision: {prec_str}")
    print(f"  Hold-out F1: {ev.get('metrics', {}).get('f1', 0):.3f}")
    print(f"  Hold-out PR-AUC: {ev.get('metrics', {}).get('prAuc', 0):.3f}")
    print(f"  Hold-out ROC-AUC: {ev.get('metrics', {}).get('rocAuc', 0):.3f}")
