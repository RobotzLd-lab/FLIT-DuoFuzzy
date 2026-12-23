"""Native exhaustive coverage of the collision-check grid, including early rejection."""
from pathlib import Path
import subprocess
import tempfile
import unittest

BASE=Path(__file__).resolve().parents[1]


class FullGridTests(unittest.TestCase):
    def test_every_point_checked_once_and_every_single_blocked_point_detected(self):
        with tempfile.TemporaryDirectory() as directory:
            binary=Path(directory)/'grid_check'
            subprocess.run(['c++','-std=c++17','-O2','-I',str(BASE/'cpp'),
                            str(BASE/'cpp/full_grid_check.cpp'),'-o',str(binary)],check=True,capture_output=True)
            result=subprocess.run([str(binary)],check=True,capture_output=True,text=True)
            self.assertIn('full-grid cases=45159',result.stdout)


if __name__=='__main__':unittest.main()
