"""Run a Blender script with the `bpy` PyPI module instead of the Blender app (Linux / no GPU).
   python src/bpyrun.py src/film.py -- 3      ==   blender -b --factory-startup -P src/film.py -- 3"""
import sys, runpy
import bpy  # noqa: F401  (initialises Blender)
script = sys.argv[1]
sys.argv = ['blender', '-b', '--factory-startup', '-P'] + sys.argv[1:]
runpy.run_path(script, run_name='__main__')
