"""Read-only Hub state audit after an uncertain or rejected upload."""
import argparse
import json
from pathlib import Path
from huggingface_hub import HfApi

PREFIX = 'experiments/nav3r_v030_repro_completion_20260912/'

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.output.exists(): raise FileExistsError(a.output)
    info = HfApi().model_info('AIGeeksGroup/Nav3R', files_metadata=True)
    files = [{'path':x.rfilename, 'bytes':x.size} for x in info.siblings
             if x.rfilename.startswith(PREFIX)]
    result = {'repository':'AIGeeksGroup/Nav3R','revision':info.sha,
              'prefix':PREFIX, 'published_files':files,
              'scope':'read-only current committed tree, not uncommitted transfer storage'}
    a.output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))

if __name__ == '__main__': main()
