@echo off
rem Used by msemblator_gui.cmd and msemblator.cmd. Chooses how MS-Emblator's environment is made:
rem   micromamba set up before (.mamba)         -> the micromamba environment of environment.yml (.mamba\env)
rem   conda (Miniconda / Miniforge / Anaconda)  -> the conda environment of environment.yml
rem   Python 3.10-3.12 (no conda)               -> a Python venv in .venv (Python 3.12 from python.org)
rem   nothing installed                         -> micromamba is downloaded into .mamba (no installation)
rem MSEMBLATOR_USE_VENV=1 forces the venv, MSEMBLATOR_USE_MICROMAMBA=1 micromamba.
rem Sets MSEMBLATOR_PYTHON (the Python that runs scripts\msemblator_env.py),
rem MSEMBLATOR_MODE (--conda "<conda.exe>", --micromamba "<micromamba.exe>" or --venv)
rem and MSEMBLATOR_MAMBA_DIR (default: .mamba in the repository).
set "MSEMBLATOR_PYTHON="
set "MSEMBLATOR_MODE="
if not defined MSEMBLATOR_MAMBA_DIR for %%I in ("%~dp0..\.mamba") do set "MSEMBLATOR_MAMBA_DIR=%%~fI"
if /i "%MSEMBLATOR_USE_VENV%"=="1" goto :venv_only
if /i "%MSEMBLATOR_USE_MICROMAMBA%"=="1" goto :micromamba
if exist "%MSEMBLATOR_MAMBA_DIR%\micromamba.exe" goto :micromamba
call :find_conda
if defined MSEMBLATOR_MODE exit /b 0
call :find_python
if defined MSEMBLATOR_MODE exit /b 0
goto :micromamba

:venv_only
call :find_python
if defined MSEMBLATOR_MODE exit /b 0
echo MSEMBLATOR_USE_VENV=1 is set, but Python 3.12 was not found.
echo Install it from https://www.python.org/downloads/ (MetFrag also needs Java 21 or newer).
exit /b 1

:micromamba
set "MSEMBLATOR_MICROMAMBA=%MSEMBLATOR_MAMBA_DIR%\micromamba.exe"
if not exist "%MSEMBLATOR_MICROMAMBA%" call :download_micromamba || exit /b 1
rem A small Python of its own runs scripts\msemblator_env.py, so the main environment can be remade.
set "MSEMBLATOR_PYTHON=%MSEMBLATOR_MAMBA_DIR%\launcher\python.exe"
if exist "%MSEMBLATOR_PYTHON%" goto :micromamba_ready
echo Installing a small Python 3.12 for the MS-Emblator launcher (once).
"%MSEMBLATOR_MICROMAMBA%" create -y --no-rc -r "%MSEMBLATOR_MAMBA_DIR%" -p "%MSEMBLATOR_MAMBA_DIR%\launcher" -c conda-forge python=3.12 || exit /b 1
:micromamba_ready
set "MSEMBLATOR_MODE=--micromamba "%MSEMBLATOR_MICROMAMBA%""
exit /b 0

:download_micromamba
rem micromamba (BSD-3-Clause) from its official releases, checked against the SHA-256 below.
set "MICROMAMBA_URL=https://github.com/mamba-org/micromamba-releases/releases/download/2.10.0-0/micromamba-win-64"
set "MICROMAMBA_SHA256=f8b4284bd4eb1134122eaf93b3ea6c7be567e596de5829e1a6f478e34e41974a"
echo Neither conda nor Python was found. Downloading micromamba (12 MB, once) into
echo   %MSEMBLATOR_MAMBA_DIR%
echo It needs no installation; MS-Emblator's environment is then made in that folder.
if not exist "%MSEMBLATOR_MAMBA_DIR%" mkdir "%MSEMBLATOR_MAMBA_DIR%" || exit /b 1
curl.exe -fL --retry 3 -o "%MSEMBLATOR_MICROMAMBA%.part" "%MICROMAMBA_URL%"
if errorlevel 1 goto :download_failed
set "MICROMAMBA_HASH="
for /f "delims=" %%H in ('certutil -hashfile "%MSEMBLATOR_MICROMAMBA%.part" SHA256 ^| findstr /v ":"') do if not defined MICROMAMBA_HASH set "MICROMAMBA_HASH=%%H"
if defined MICROMAMBA_HASH set "MICROMAMBA_HASH=%MICROMAMBA_HASH: =%"
if /i not "%MICROMAMBA_HASH%"=="%MICROMAMBA_SHA256%" goto :checksum_failed
move /y "%MSEMBLATOR_MICROMAMBA%.part" "%MSEMBLATOR_MICROMAMBA%" >nul || exit /b 1
exit /b 0

:download_failed
del "%MSEMBLATOR_MICROMAMBA%.part" 2>nul
echo Downloading micromamba failed. Check the internet connection (behind a proxy, set
echo HTTPS_PROXY) and start again, or install Miniforge: https://conda-forge.org/download/
exit /b 1

:checksum_failed
del "%MSEMBLATOR_MICROMAMBA%.part" 2>nul
echo The downloaded micromamba does not match its SHA-256 checksum and was deleted. Start again.
exit /b 1

:find_conda
set "MSEMBLATOR_CONDA="
if defined CONDA_EXE if exist "%CONDA_EXE%" set "MSEMBLATOR_CONDA=%CONDA_EXE%"
if not defined MSEMBLATOR_CONDA for %%C in (conda.exe) do if not "%%~$PATH:C"=="" set "MSEMBLATOR_CONDA=%%~$PATH:C"
for %%R in ("%USERPROFILE%\miniforge3" "%USERPROFILE%\miniconda3" "%USERPROFILE%\anaconda3" "%LOCALAPPDATA%\miniforge3" "%LOCALAPPDATA%\miniconda3" "%LOCALAPPDATA%\anaconda3" "%ProgramData%\miniforge3" "%ProgramData%\miniconda3" "%ProgramData%\anaconda3" "C:\anaconda" "C:\anaconda3" "C:\miniconda3") do (
  if not defined MSEMBLATOR_CONDA if exist "%%~R\Scripts\conda.exe" set "MSEMBLATOR_CONDA=%%~R\Scripts\conda.exe"
)
if not defined MSEMBLATOR_CONDA exit /b 0
for %%I in ("%MSEMBLATOR_CONDA%\..\..") do set "MSEMBLATOR_PYTHON=%%~fI\python.exe"
if not exist "%MSEMBLATOR_PYTHON%" (
  set "MSEMBLATOR_PYTHON="
  exit /b 0
)
set "MSEMBLATOR_MODE=--conda "%MSEMBLATOR_CONDA%""
exit /b 0

:find_python
rem The Python launcher first (it knows every installed version), then python on PATH
rem if it is 3.10-3.12 (numpy 1.26 and RDKit 2023.9 have no packages for 3.13).
for /f "delims=" %%P in ('py -3.12 -c "import sys; print(sys.executable)" 2^>nul') do set "MSEMBLATOR_PYTHON=%%P"
if not defined MSEMBLATOR_PYTHON for /f "delims=" %%P in ('python -c "import sys; v = sys.version_info; print(sys.executable) if v.major == 3 and 10 <= v.minor <= 12 else None" 2^>nul') do if not "%%P"=="None" set "MSEMBLATOR_PYTHON=%%P"
if defined MSEMBLATOR_PYTHON set "MSEMBLATOR_MODE=--venv"
exit /b 0
