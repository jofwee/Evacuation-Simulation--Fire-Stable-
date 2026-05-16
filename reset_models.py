#!/usr/bin/env python3
"""
Reset all trained models to force retraining from scratch.
Simply run: python reset_models.py
"""

import os
import shutil

def reset_models():
    model_dir = './model'
    model_files = ['model.pth', 'model_consistent.pth', 'checkpoint_meta.json']
    
    if not os.path.exists(model_dir):
        print(f'Model directory {model_dir} does not exist. Nothing to reset.')
        return
    
    reset_count = 0
    for filename in model_files:
        filepath = os.path.join(model_dir, filename)
        if os.path.exists(filepath):
            try:
                os.remove(filepath)
                print(f'[OK] Deleted {filepath}')
                reset_count += 1
            except Exception as e:
                print(f'[ERROR] Failed to delete {filepath}: {e}')
        else:
            print(f'[INFO] Not found: {filepath}')
    
    if reset_count > 0:
        print(f'\n[SUCCESS] Reset complete: {reset_count} model file(s) deleted.')
        print('Agents will now relearn from scratch on next training run.')
    else:
        print('\n[INFO] No model files found to reset.')

if __name__ == '__main__':
    reset_models()
