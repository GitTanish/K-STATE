$ErrorActionPreference = 'Continue'
Set-Location -LiteralPath 'C:\Users\Admin\Downloads\K-STATE'
$env:PYTHONIOENCODING = 'utf-8'
$env:KSTATE_STAGE_CACHE = '0'
$log = 'C:\Users\Admin\Downloads\K-STATE\evaluation\results\gate_repro_run1.log'
& 'C:\Users\Admin\Downloads\K-STATE\.venv\Scripts\python.exe' `
  'C:\Users\Admin\Downloads\K-STATE\evaluation\suite\gate_repro_harness.py' `
  --mode run *>&1 | Out-File -FilePath $log -Encoding utf8 -Append
Write-Output ('FINISHED at ' + (Get-Date -Format o)) | Out-File -FilePath $log -Encoding utf8 -Append
