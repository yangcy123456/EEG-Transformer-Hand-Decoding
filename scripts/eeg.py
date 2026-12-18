"""Source checkout launcher. No installation of the project itself is required."""
import sys
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import os
os.environ["PYTHONPATH"]=os.pathsep.join([sys.path[0],*([os.environ["PYTHONPATH"]] if os.environ.get("PYTHONPATH") else [])])
from src.training.cli import main
if __name__=="__main__":
    main()
