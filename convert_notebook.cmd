@echo off
REM ============================================================
REM Convert a Jupyter notebook (.ipynb) to a plain Python script (.py)
REM ============================================================

set NOTEBOOK=C:\Users\Lenovo\Downloads\railway_analysis_corrected_(2) (3).ipynb

echo Installing/upgrading nbconvert (needed for conversion)...
python -m pip install --upgrade nbconvert jupyter

echo.
echo Converting notebook to .py script...
python -m jupyter nbconvert --to script "%NOTEBOOK%"

if errorlevel 1 (
    echo.
    echo Conversion failed. Check the error above.
    pause
    exit /b 1
)

echo.
echo Done! The .py file was created in the same folder as the notebook:
echo C:\Users\Lenovo\Downloads\
pause
