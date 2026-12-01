# Recreate COCO-format data structure using junctions (dirs) + hardlinks (files)
# 倉庫根由腳本位置推得；跨機可跑，不再寫死本機桌面路徑
$baseDir = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$cocoDir = Join-Path $baseDir "data\splits_coco"
$srcImages = Join-Path $baseDir "data\splits\images"
$srcAnnotations = Join-Path $baseDir "data\splits"

# Remove old coco dir if exists
if (Test-Path $cocoDir) { Remove-Item $cocoDir -Recurse -Force }
New-Item -ItemType Directory $cocoDir | Out-Null

# Junctions for images (directory-level links, no disk overhead)
New-Item -ItemType Junction -Path (Join-Path $cocoDir "train2017") -Target (Join-Path $srcImages "train") | Out-Null
New-Item -ItemType Junction -Path (Join-Path $cocoDir "val2017") -Target (Join-Path $srcImages "val") | Out-Null

# Hardlinks for annotations (file-level links, zero-copy)
New-Item -ItemType Directory (Join-Path $cocoDir "annotations") | Out-Null
New-Item -ItemType HardLink -Path (Join-Path $cocoDir "annotations\instances_train2017.json") -Target (Join-Path $srcAnnotations "train_dcp.json") | Out-Null
New-Item -ItemType HardLink -Path (Join-Path $cocoDir "annotations\instances_val2017.json") -Target (Join-Path $srcAnnotations "val.json") | Out-Null

Write-Output "=== Data restructured ==="
Get-ChildItem $cocoDir | ForEach-Object { Write-Output ("dir: " + $_.Name) }
Get-ChildItem (Join-Path $cocoDir "annotations") | ForEach-Object {
    Write-Output ("file: " + $_.Name + " (" + [math]::Round($_.Length/1MB,1) + " MB)")
}
