param([switch]$CpuAuxiliary)
$ErrorActionPreference = 'Stop'
$taskProjectRoot = Split-Path -Parent $PSScriptRoot
$taskPrefix = Join-Path $env:USERPROFILE 'anaconda3\envs\adv_cv_project'
$taskPython = Join-Path $taskPrefix 'python.exe'
$taskD2Source = Join-Path $taskPrefix 'src\detectron2'
$taskLogDirectory = Join-Path $taskProjectRoot 'outputs\coco_readiness\runtime_windows'
$taskVSWhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
if (-not (Test-Path -LiteralPath $taskPython)) { throw 'Create the adv_cv_project Conda environment first.' }
if (-not (Test-Path -LiteralPath $taskVSWhere)) { throw 'Install Microsoft C++ Build Tools first.' }
$taskVSInstall = & $taskVSWhere -all -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $taskVSInstall) { throw 'The Microsoft C++ Build Tools installation is not complete.' }
New-Item -ItemType Directory -Path $taskLogDirectory -Force | Out-Null
Start-Transcript -Path (Join-Path $taskLogDirectory 'detectron2-build.log')
try {
    # Keep shared Windows user packages out of this isolated environment.
    $env:PYTHONNOUSERSITE = '1'
    Copy-Item -LiteralPath (Join-Path $taskProjectRoot 'scripts\adv_cv_isolation.py') -Destination (Join-Path $taskPrefix 'Lib\site-packages\adv_cv_isolation.py') -Force
    [System.IO.File]::WriteAllText((Join-Path $taskPrefix 'Lib\site-packages\adv_cv_isolation.pth'), "import adv_cv_isolation`n", [System.Text.UTF8Encoding]::new($false))
    $env:PATH = "$taskPrefix;$taskPrefix\Scripts;$taskPrefix\Library\bin;$env:PATH"
    & (Join-Path $taskVSInstall 'Common7\Tools\Launch-VsDevShell.ps1') -Arch amd64 -HostArch amd64 -SkipAutomaticLocation
    if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)) { throw 'The C++ compiler is not ready.' }
    if (-not (Test-Path -LiteralPath (Join-Path $env:WindowsSdkDir "Include\$env:WindowsSDKVersion\um\Windows.h"))) {
        throw 'The Windows SDK headers are not ready.'
    }
    $env:DISTUTILS_USE_SDK = '1'
    $env:MSSdk = '1'
    $env:MAX_JOBS = '2'
    $env:TORCH_CUDA_ARCH_LIST = '12.0'
    if ($CpuAuxiliary) {
        # This affects the build process only. Standard model CUDA kernels are
        # supplied by PyTorch/torchvision; optional custom D2 CUDA ops are omitted.
        $env:CUDA_VISIBLE_DEVICES = '-1'
        $env:FORCE_CUDA = '0'
    } else {
        $env:FORCE_CUDA = '1'
    }
    if (-not (Test-Path -LiteralPath (Join-Path $taskD2Source '.git'))) {
        git clone --filter=blob:none --no-checkout https://github.com/facebookresearch/detectron2.git $taskD2Source
        if ($LASTEXITCODE -ne 0) { throw 'Detectron2 clone failed.' }
    }
    git -C $taskD2Source fetch --depth 1 origin 247691a1c292654867deb35cabb27f18d75a1363
    if ($LASTEXITCODE -ne 0) { throw 'Detectron2 fetch failed.' }
    git -C $taskD2Source checkout --detach 247691a1c292654867deb35cabb27f18d75a1363
    if ($LASTEXITCODE -ne 0) { throw 'Detectron2 checkout failed.' }
    & $taskPython -s -m pip install --no-build-isolation --verbose $taskD2Source
    if ($LASTEXITCODE -ne 0) { throw 'Detectron2 build failed; inspect detectron2-build.log.' }
    Remove-Item Env:CUDA_VISIBLE_DEVICES -ErrorAction SilentlyContinue
    & $taskPython -s -m ipykernel install --user --name adv_cv_project --display-name 'Python (adv_cv_project)'
    if ($LASTEXITCODE -ne 0) { throw 'Kernel registration failed.' }
    $taskKernelPath = Join-Path $env:APPDATA 'jupyter\kernels\adv_cv_project\kernel.json'
    $taskKernel = Get-Content -LiteralPath $taskKernelPath -Raw | ConvertFrom-Json
    $taskKernel.argv = @($taskKernel.argv[0], '-s') + @($taskKernel.argv | Select-Object -Skip 1)
    $taskKernel | Add-Member -NotePropertyName env -NotePropertyValue @{PYTHONNOUSERSITE='1'} -Force
    [System.IO.File]::WriteAllText($taskKernelPath, ($taskKernel | ConvertTo-Json -Depth 8), [System.Text.UTF8Encoding]::new($false))
    & $taskPython -s -m pip check
    if ($LASTEXITCODE -ne 0) { throw 'Package dependency check failed.' }
    & $taskPython -s -m pip freeze | Set-Content -LiteralPath (Join-Path $taskLogDirectory 'pip-freeze.txt') -Encoding utf8
    & $taskPython -s -m detectron2.utils.collect_env | Set-Content -LiteralPath (Join-Path $taskLogDirectory 'collect-env.txt') -Encoding utf8
    if ($LASTEXITCODE -ne 0) { throw 'Detectron2 environment collection failed.' }
} finally {
    Stop-Transcript
}
