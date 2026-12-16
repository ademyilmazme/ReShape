@echo off
rem ReShape launcher: activates the project's Conda environment (.venv next to this file) and
rem runs ReShape from src\, so nothing has to be installed. Works from cmd, PowerShell
rem (.\run.bat) or a double-click.
rem
rem   run.bat                          desktop GUI (also: run.bat gui)
rem   run.bat --help                   list the commands
rem   run.bat mode1 --mesh part.stl --tier standard --out job1
rem   run.bat mode2 --reference part.step --mesh deformed.stl --out job2
rem   run.bat morph --reference part.step --nodes field.csv --semantics forward --out job3
rem   run.bat adapters nx --step job1\outputs\result.step --out part.prt
rem
rem The exit code is ReShape's: 0 success, 1 failed, 2 usage error, 3 inconclusive or not
rem resolvable, 130 cancelled.

setlocal
set "ROOT=%~dp0"
set "ENV=%ROOT%.venv"

if not exist "%ENV%\python.exe" (
    echo ReShape: Conda environment not found: "%ENV%"
    echo Create it first: see README.md, section Environment.
    set "RC=1"
    goto :end
)

rem Conda: CONDA_EXE if set, else the usual install folders, else conda.bat on PATH.
set "CONDA_BAT="
if defined CONDA_EXE for %%I in ("%CONDA_EXE%\..\..") do if exist "%%~fI\condabin\conda.bat" set "CONDA_BAT=%%~fI\condabin\conda.bat"
for %%D in ("%ProgramData%\miniconda3" "%USERPROFILE%\miniconda3" "%LOCALAPPDATA%\miniconda3" "%ProgramData%\anaconda3" "%USERPROFILE%\anaconda3") do if not defined CONDA_BAT if exist "%%~D\condabin\conda.bat" set "CONDA_BAT=%%~D\condabin\conda.bat"
if not defined CONDA_BAT for /f "delims=" %%C in ('where conda.bat 2^>nul') do if not defined CONDA_BAT set "CONDA_BAT=%%C"
if not defined CONDA_BAT (
    echo ReShape: Conda not found. Install Miniconda, or set CONDA_EXE to its conda.exe.
    set "RC=1"
    goto :end
)

rem Activation puts the environment's libraries first on PATH; running its python.exe
rem directly can load NumPy or OpenCascade DLLs from the base installation and crash.
call "%CONDA_BAT%" activate "%ENV%"
if errorlevel 1 (
    echo ReShape: could not activate "%ENV%"
    set "RC=1"
    goto :end
)
set "PYTHONPATH=%ROOT%src"

if "%~1"=="" goto :gui
if /i "%~1"=="gui" goto :gui
if /i "%~1"=="adapters" goto :adapters

python -m reshape %*
set "RC=%ERRORLEVEL%"
goto :end

:gui
python -m reshape_gui
set "RC=%ERRORLEVEL%"
rem Keep the window open when the GUI fails, so the error can be read.
if not "%RC%"=="0" pause
goto :end

:adapters
shift
set "ARGS="
:collect
if "%~1"=="" goto :run_adapters
set ARGS=%ARGS% %1
shift
goto :collect
:run_adapters
python -m reshape_adapters %ARGS%
set "RC=%ERRORLEVEL%"
goto :end

:end
endlocal & exit /b %RC%
