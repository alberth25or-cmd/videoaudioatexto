@echo off
set HF_HUB_DISABLE_SYMLINKS_WARNING=1
set PYTHONWARNINGS=ignore::UserWarning:pyannote
py -3.13 "%~dp0transcribe.py" %*
