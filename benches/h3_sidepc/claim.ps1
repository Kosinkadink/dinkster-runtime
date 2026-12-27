param(
    [Parameter(Mandatory)][ValidatePattern('^(managed-h3(clean|ck2)|stock-h3)-[a-z0-9-]+$')][string]$Tag,
    [Parameter(Mandatory)][long]$PriorPages,
    [Parameter(Mandatory)][ValidatePattern('^0( [1-5])+$')][string]$Cases
)
$ErrorActionPreference = 'Stop'
if ((Split-Path -Leaf $pwd.Path) -ne 'sm86-comparison-2374') {throw 'Wrong lane'}
if ((Test-Path "$Tag.log") -or (Test-Path "$Tag-pressure.csv")) {throw 'Use a new tag'}
$managed=$Tag.StartsWith('managed-')
$policy=if($managed){'comfy_kitchen_int8'}else{'ck'}
$env:DINKSTER_FFI_LIB=$null
if($managed){
    $arm=if($Tag.StartsWith('managed-h3ck2-')){'ck2'}else{'clean'}
    if ($Tag.StartsWith('managed-h3clean-first-trace-')) {$arm='spans'}
    $env:DINKSTER_FFI_LIB="$pwd\h3full\$arm-target\release\dinkster_ffi.dll"
    if ((Get-FileHash $env:DINKSTER_FFI_LIB).Hash -ne $env:SM86_EXPECTED_SHA) {throw 'Wrong build'}
    if (Get-NetTCPConnection -LocalPort 24786 -State Listen -ErrorAction SilentlyContinue) {throw 'Busy port'}
    $install="$pwd\managed-h3full\installation"
    $build=(Get-Content "$install\current" -Raw).Trim()
    $python="$install\builds\$build\python\python.exe"
    if (!(Test-Path $python)) {throw 'Missing supervisor'}
}
$ram=(Get-CimInstance Win32_OperatingSystem).TotalVisibleMemorySize/1024
$history=[Collections.Generic.Queue[object]]::new()
$clock=[Diagnostics.Stopwatch]::StartNew()
# PriorPages must be the raw counter at or before the preceding 300-second window.
$history.Enqueue(@(0,$PriorPages))
$prev=$null
$since=$null
function Sample {
    $r=Get-CimInstance Win32_PerfRawData_PerfOS_Memory
    $now=$clock.Elapsed.TotalSeconds
    $used=100*(1-$r.AvailableMBytes/$ram)
    $commit=100*$r.CommittedBytes/$r.CommitLimit
    $out=[long]$r.PagesOutputPersec
    $reads=[long]$r.PagesInputPersec
    if(!$prev){$prev=@(($now-1),$out,$reads)}
    if($out -lt $PriorPages -or $out -lt $prev[1]){throw 'Counter discontinuity'}
    # Keep the last sample at or before the boundary, even across sampling gaps.
    if($prev[0] -le $now-300){$boundary=$prev[1]}
    while($history.Count -and $history.Peek()[0] -le $now-300){$boundary=$history.Dequeue()[1]}
    $history.Enqueue(@($now,$out))
    $rolling=$out-$boundary
    $rate=($out-$prev[1])/($now-$prev[0]);$inputRate=($reads-$prev[2])/($now-$prev[0])
    $prev=@($now,$out,$reads)
    if($used -ge 95 -or ($used -ge 90 -and ($rate -ge 256 -or $inputRate -ge 4096))){if($null -eq $since){$since=$now}}else{$since=$null}
    Add-Content "$Tag-pressure.csv" "$(Get-Date -Format o),$used,$commit,$out,$rolling,$rate,$inputRate,$($r.AvailableMBytes)"
    if($r.AvailableMBytes -lt 2048 -or $used -ge 98 -or $commit -ge 95 -or $rolling -ge 16384 -or ($null -ne $since -and $now-$since -ge 5)){throw 'Pressure stop'}
}
$boundary=$PriorPages
$locks = @()
$uuid = 'GPU-720010eb-edb5-6aa2-0c88-7b4db07d47b7'
function CheckGpu {
    $report = nvidia-smi -q -x
    if ($LASTEXITCODE -ne 0) { throw 'GPU query failed' }
    $xml = [xml]($report -join "`n")
    $cards = $xml.SelectNodes('/nvidia_smi_log/gpu')
    if ($cards.Count -ne 1 -or $cards[0].uuid -ne $uuid -or $xml.nvidia_smi_log.driver_version -ne '610.88') {
        throw 'Unexpected GPU or driver'
    }
    $card = $cards[0]
    if ($card.fb_memory_usage.used -notmatch '^(\d+) MiB$' -or [long]$Matches[1] -ge 1024) { throw 'GPU memory admission failed' }
    if ($card.utilization.gpu_util -notmatch '^(\d+)\s*%$' -or [long]$Matches[1] -ge 10) { throw 'GPU utilization admission failed' }
    $processes = $card.SelectSingleNode('processes')
    if ($null -eq $processes -or $processes.SelectNodes('./text()[normalize-space()]').Count) { throw 'Missing GPU process data' }
    foreach ($entry in $processes.SelectNodes('*')) {
        if ($entry.LocalName -ne 'process_info' -or $entry.type -notin @('G','C+G')) { throw 'Competing compute or invalid GPU process data' }
    }
}
try {
    foreach ($path in @('C:\gpu-claims\gpu0.lock','C:\Users\kosin\gpu-claims\gpu0.lock')) {
        $locks += [IO.File]::Open($path,'Open','ReadWrite','None')
    }
    CheckGpu
    . Sample
    if($r.AvailableMBytes -lt 32768 -or $used -ge 90 -or $commit -ge 90 -or (Get-PSDrive C).Free -lt 200GB){throw 'Admission failed'}
    $line = "$(Get-Date -Format o) T-01a2b5c0-b51e-705d-b42c-c2d6a397fee6 SM86 H3 $uuid $Tag"
    Add-Content C:\Users\kosin\gpu-claims\gpu0.claims $line
    foreach ($f in $locks) {
        $f.Position=$f.Length
        $f.Write([Text.Encoding]::ASCII.GetBytes("`r`n$line`r`n"))
        $f.Flush()
    }
    $env:CUDA_VISIBLE_DEVICES=$uuid
    $env:HOME="$pwd\home"; $env:USERPROFILE=$env:HOME; $env:LOCALAPPDATA="$pwd\local"; $env:APPDATA="$pwd\roaming"
    $env:DINKSTER_HOME="$pwd\home\Dinkster"; $env:XDG_DATA_HOME="$pwd\data"; $env:TEMP="$pwd\tmp"; $env:TMP=$env:TEMP
    $env:PATH="$pwd\stock\Lib\site-packages\torch\lib;C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0\bin\x64;$env:PATH"
    $p=Start-Process .\stock\Scripts\python.exe -ArgumentList "-B -u `"$PSScriptRoot\series.py`" $Tag $policy $Cases" -PassThru -RedirectStandardOutput "$Tag.log" -RedirectStandardError "$Tag.err" -NoNewWindow
    try {
        while(!$p.WaitForExit(1000)){. Sample}
        . Sample
    } catch {
        try {
            if(!$p.HasExited){$p.Kill($true);$p.WaitForExit()}
        } finally {
            if($managed){& $python -I -B -m dinkster_supervisor.environment --root $install stop --yes}
        }
        throw
    }
    if($p.ExitCode){throw "$Tag failed"}
} finally {foreach ($f in $locks) {$f.Dispose()}}
