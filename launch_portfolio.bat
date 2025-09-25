@echo off
echo ========================================
echo     Portfolio Project Launcher
echo ========================================
echo.
echo Available Projects:
echo 1. Customer Segmentation Analysis
echo 2. Predictive Analytics Dashboard  
echo 3. Sentiment Analysis Tool
echo 4. Fraud Detection System
echo 5. Data Visualization Platform (HTML)
echo 6. Recommendation Engine
echo 7. Market Basket Analysis
echo 8. Churn Prediction
echo 9. Open Portfolio Website
echo 0. Exit
echo.

set /p choice="Enter your choice (0-9): "

if "%choice%"=="1" (
    echo Launching Customer Segmentation Analysis...
    python run_project.py customer-segmentation
) else if "%choice%"=="2" (
    echo Launching Predictive Analytics Dashboard...
    python run_project.py predictive-dashboard
) else if "%choice%"=="3" (
    echo Launching Sentiment Analysis Tool...
    python run_project.py sentiment-analysis
) else if "%choice%"=="4" (
    echo Launching Fraud Detection System...
    python run_project.py fraud-detection
) else if "%choice%"=="5" (
    echo Opening Data Visualization Platform...
    start projects\data-visualization\index.html
) else if "%choice%"=="6" (
    echo Launching Recommendation Engine...
    python run_project.py recommendation-engine
) else if "%choice%"=="7" (
    echo Launching Market Basket Analysis...
    python run_project.py market-basket-analysis
) else if "%choice%"=="8" (
    echo Launching Churn Prediction...
    python run_project.py churn-prediction
) else if "%choice%"=="9" (
    echo Opening Portfolio Website...
    start index.html
) else if "%choice%"=="0" (
    echo Goodbye!
    exit
) else (
    echo Invalid choice. Please try again.
    pause
    goto :eof
)

pause