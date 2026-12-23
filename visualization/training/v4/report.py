"""Regenerate the frozen V4 training and demonstration delivery."""
from pathlib import Path
import runpy
runpy.run_path(str(Path(__file__).with_name('deliver.py')),run_name='__main__')
