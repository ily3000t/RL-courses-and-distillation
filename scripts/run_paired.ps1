param(
    [Parameter(Mandatory)][ValidateSet('Probe','Controls','Curriculum','Distillation','Holdout','Smoke')][string]$Phase,
    [string]$Archive = 'E:\Model Distillation\RL-courses-and-distillation\runs',
    [string]$Root = 'runs/paired-v1',
    [string]$Settings = 'configs/paired.json',
    [int[]]$Seeds = (42..46),
    [string]$Python = 'E:\Programs\EnvAnaconda3\envs\pytorch\python.exe'
)
$ErrorActionPreference = 'Stop'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
Set-Location -LiteralPath (Join-Path $PSScriptRoot '..')
function Invoke-Paired([string[]]$Arguments) {
    & $Python -B -m rl_courses.paired @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Paired command failed: $Arguments" }
}
$trainingProbe = "$Root/probe-train"
$testProbe = "$Root/probe-test"
if ($Phase -eq 'Probe' -or $Phase -eq 'Holdout') {
    $split = if ($Phase -eq 'Probe') { 'train' } else { 'test' }
    Invoke-Paired @('probe','--settings',$Settings,'--archive',$Archive,'--split',$split,'--output',"$Root/probe-$split")
    return
}
$controls = @('bc','true','shuffle','offset')
$courses = @('uniform','merge-failure','plr','pair-static','pair-adaptive')
$students = @('winner-bc','pair-contrast')
$smoke = $Phase -eq 'Smoke'
switch ($Phase) {
    'Controls' { $arms = $controls }
    'Curriculum' { $arms = $courses }
    'Distillation' { $arms = $students }
    'Smoke' { $arms = $controls + $students + $courses }
}
if ($Phase -ne 'Controls') {
    $summary = Get-Content -Raw -LiteralPath "$trainingProbe/summary.json" | ConvertFrom-Json
    if ($summary.reversals -eq 0) {
        if (-not $smoke) { throw 'Zero training reversals. The paired study is unidentifiable.' }
        $arms = $arms | Where-Object { $_ -notin @('pair-static','pair-adaptive','pair-contrast') }
    }
}
if ($smoke) { $Seeds = @(42) }
if (-not $smoke -and $Phase -ne 'Controls' -and -not (Test-Path -LiteralPath "$testProbe/digest.json")) {
    throw 'Prepare the fixed Holdout probe before running the paired comparison.'
}
$branch = if ($smoke) { 'smoke-check' } else { 'experiments' }
foreach ($seed in $Seeds) {
    foreach ($arm in $arms) {
        $folder = "$Root/$branch/$arm/seed-$seed"
        $training = @('train','--archive',$Archive,'--settings',$Settings,'--method',$arm,'--seed',"$seed",'--output',"$folder/train")
        if ($arm -notin $controls) { $training += @('--probe',$trainingProbe) }
        if ($smoke) { $training += '--smoke' }
        Invoke-Paired $training
        $evaluation = @('evaluate','--run',"$folder/train",'--output',"$folder/eval")
        if ($arm -in $controls) { $evaluation += '--control-test' }
        elseif ($smoke) { $evaluation += @('--probe',$trainingProbe) }
        else { $evaluation += @('--probe',$testProbe) }
        Invoke-Paired $evaluation
    }
}
