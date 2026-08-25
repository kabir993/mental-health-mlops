# Start the host MLflow tracking server with HTTP artifact serving.
# Docker loads models:/MentalHealthScoreModel@champion from this process.
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

$dbPath = (Join-Path $Root "mlflow.db").Replace("\", "/")
# file:/// is required on Windows; a raw D:\ path is parsed as URI scheme "D".
$artifactDest = "file:///" + ((Join-Path $Root "mlartifacts").Replace("\", "/"))

& "$Root\.venv\Scripts\mlflow.exe" server `
    --host 0.0.0.0 `
    --port 5000 `
    --backend-store-uri "sqlite:///$dbPath" `
    --default-artifact-root "mlflow-artifacts:/" `
    --serve-artifacts `
    --artifacts-destination $artifactDest `
    --disable-security-middleware
