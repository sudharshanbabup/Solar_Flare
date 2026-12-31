#!/bin/bash
# Renders all panels with GNU Octave (same script runs in MATLAB: matlab -batch matlab_fig_1)
cd "$(dirname "$0")"
xvfb-run -a -s "-screen 0 1920x1200x24 -dpi 72" octave --no-gui --eval "graphics_toolkit('qt'); matlab_fig_1" 2>&1 | grep -v QStandardPaths
