# 批量转写 v2：读 manifest.tsv（id \t author \t title），抓音轨 → 转写 → 落盘 → 删音频
param(
  [Parameter(Mandatory = $true)][string]$Manifest,
  [int]$Skip = 0,
  [int]$Limit = 9999
)

$ErrorActionPreference = 'Continue'
$root = 'D:\deepseek-hoson'
$tools = Join-Path $root 'tools\media-import'
$py = 'D:\miniconda3\envs\dshvoice\python.exe'
$script = 'C:\Users\jed\.dsh\profiles\desktop\node_modules\dsh-voice-transcribe\py\transcribe.py'
$model = 'D:\deepseek-hoson\models\sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17'
$enc = New-Object System.Text.UTF8Encoding($false)

$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUTF8 = '1'
$tmpAudio = Join-Path $root '.tmp-batch-audio'
New-Item -ItemType Directory -Force -Path $tmpAudio | Out-Null
$env:TMP = $tmpAudio; $env:TEMP = $tmpAudio; $env:TMPDIR = $tmpAudio

$rows = [System.IO.File]::ReadAllLines($Manifest, [System.Text.Encoding]::UTF8) |
  Where-Object { $_.Trim() } |
  ForEach-Object {
    $f = $_ -split "`t"
    [pscustomobject]@{ id = $f[0].Trim(); author = $f[1]; title = $f[2] }
  }
$rows = $rows | Select-Object -Skip $Skip -First $Limit

$okCount = 0; $failCount = 0
$i = 0
foreach ($row in $rows) {
  $i++
  $id = $row.id
  $stamp = Get-Date -Format 'HH:mm:ss'
  Write-Host "[$stamp] ($i/$($rows.Count)) $id  $($row.title)"

  $outDir = Join-Path (Join-Path $root 'transcripts') $id
  if (Test-Path (Join-Path $outDir 'transcript.txt')) {
    Write-Host "  已存在，跳过"
    $okCount++
    continue
  }

  $audio = Join-Path $tmpAudio "$id.m4a"
  Remove-Item -LiteralPath $audio -Force -ErrorAction SilentlyContinue

  $grab = & node (Join-Path $tools 'grab-audio.mjs') 9334 $id $audio 2>&1 | Out-String
  if ($grab -match 'NO_MEDIA_URL' -or -not (Test-Path -LiteralPath $audio)) {
    Write-Host "  抓取失败: $($grab.Trim().Split("`n")[-1])"
    $failCount++
    continue
  }
  $sizeMb = [math]::Round((Get-Item $audio).Length / 1MB, 1)

  $outJson = Join-Path $tmpAudio "$id.json"
  $cmd = "`"$py`" `"$script`" `"$audio`" --model-dir `"$model`" --max-seconds 99999 --language zh --num-threads 8 > `"$outJson`" 2>&1"
  & cmd /c $cmd

  $text = $null; $dur = 0; $chars = 0; $sec = 0
  if (Test-Path -LiteralPath $outJson) {
    $raw = [System.IO.File]::ReadAllText($outJson, [System.Text.Encoding]::UTF8)
    try {
      $j = $raw | ConvertFrom-Json
      if ($j.ok) { $text = $j.text; $dur = $j.dur; $chars = $j.text.Length; $sec = $j.sec }
      else { Write-Host "  转写失败: $($j.error)" }
    } catch { Write-Host "  JSON 解析失败" }
  }

  if (-not $text) {
    $failCount++
    Remove-Item -LiteralPath $audio -Force -ErrorAction SilentlyContinue
    continue
  }

  New-Item -ItemType Directory -Force -Path $outDir | Out-Null
  [System.IO.File]::WriteAllText((Join-Path $outDir 'transcript.txt'), $text, $enc)
  $meta = [ordered]@{
    id = $id
    title = $row.title
    author = $row.author
    url = "https://www.douyin.com/video/$id"
    durationSec = [math]::Round($dur, 1)
    chars = $chars
    sttSec = $sec
    engine = 'sensevoice'
    fixApplied = $false
    transcribedAt = (Get-Date -Format 'yyyy-MM-dd HH:mm:ss')
  }
  [System.IO.File]::WriteAllText((Join-Path $outDir 'meta.json'), ($meta | ConvertTo-Json), $enc)

  Remove-Item -LiteralPath $audio -Force -ErrorAction SilentlyContinue
  Remove-Item -LiteralPath $outJson -Force -ErrorAction SilentlyContinue
  Write-Host "  完成: ${sizeMb}MB 音频 -> $chars 字，$([math]::Round($dur/60,1)) 分钟，转写 $sec 秒"
  $okCount++
}

Write-Host ''
Write-Host "=== 汇总: 成功 $okCount，失败 $failCount ==="
