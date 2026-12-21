# Build CleanRoom Guitar Rig Android APK (dual ABI: arm64-v8a + x86_64 for phones & BlueStacks 5!)
$ErrorActionPreference = 'Stop'

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RustRigDir = (Resolve-Path "$ScriptDir\..\..").Path
$JniLibs = Join-Path $ScriptDir "app\src\main\jniLibs"

# Locate JDK 17, Android SDK, NDK 27, and Gradle
$JdkDir = Get-ChildItem "C:\Program Files\Eclipse Adoptium\jdk-17*" -Directory -ErrorAction SilentlyContinue | Select-Object -First 1
if (-not $JdkDir -and $env:JAVA_HOME) { $JdkDir = Get-Item $env:JAVA_HOME }
if (-not $JdkDir) { throw "JDK 17 not found! Install Eclipse Temurin 17 or set JAVA_HOME." }

$SdkDir = if ($env:ANDROID_HOME) { $env:ANDROID_HOME } else { "C:\Android\Sdk" }
$NdkDir = Get-ChildItem "$SdkDir\ndk\*" -Directory -ErrorAction SilentlyContinue | Sort-Object Name -Descending | Select-Object -First 1
if (-not $NdkDir) { throw "Android NDK not found under $SdkDir\ndk\" }

$GradleBin = if (Get-Command gradle -ErrorAction SilentlyContinue) {
    (Get-Command gradle).Source
} else {
    "C:\Android\gradle-8.10.2\bin\gradle.bat"
}

$env:JAVA_HOME = $JdkDir.FullName
$env:ANDROID_HOME = $SdkDir
$env:ANDROID_SDK_ROOT = $SdkDir
$env:ANDROID_NDK_HOME = $NdkDir.FullName
$env:PATH = "$($env:JAVA_HOME)\bin;$SdkDir\platform-tools;$env:PATH"

New-Item -ItemType Directory -Force -Path $JniLibs | Out-Null

Write-Output "[1/3] Compiling Rust DSP + UI + Oboe for arm64-v8a & x86_64 (release, 16 KB ELF page alignment)..."
Push-Location $RustRigDir
try {
    # 16 KB ELF page alignment required for Android 15 / 16 (Xiaomi 14 HyperOS 2/3 & Google Play)
    $env:CARGO_TARGET_AARCH64_LINUX_ANDROID_RUSTFLAGS = "-C link-arg=-Wl,-z,max-page-size=16384"
    $env:CARGO_TARGET_X86_64_LINUX_ANDROID_RUSTFLAGS  = "-C link-arg=-Wl,-z,max-page-size=16384"
    cargo ndk `
        -t arm64-v8a `
        -t x86_64 `
        -P 27 `
        -o $JniLibs `
        build -p rig_standalone --release
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} finally {
    Pop-Location
}

Write-Output "[2/3] Bundling libc++_shared.so for both ABIs..."
$abiMap = @{
    "arm64-v8a" = "aarch64-linux-android"
    "x86_64"    = "x86_64-linux-android"
}
foreach ($abi in $abiMap.Keys) {
    $triple = $abiMap[$abi]
    $cxx = Get-ChildItem "$($NdkDir.FullName)\toolchains\llvm\prebuilt" -Recurse -Filter "libc++_shared.so" |
        Where-Object { $_.FullName -like "*\$triple\*" } | Select-Object -First 1
    if ($cxx) {
        Copy-Item -Force $cxx.FullName (Join-Path $JniLibs "$abi\libc++_shared.so")
        Write-Output "  Bundled $abi\libc++_shared.so"
    }
}

Write-Output "[3/3] Assembling installable APK via Gradle (assembleDebug with release Rust .so)..."
Push-Location $ScriptDir
try {
    # Remove stale incremental APK so ZipFlinger never leaves fragmented free-space holes
    Remove-Item -Force -ErrorAction SilentlyContinue "app\build\outputs\apk\debug\app-debug.apk"
    & $GradleBin assembleDebug
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} finally {
    Pop-Location
}

$ApkSrc = Join-Path $ScriptDir "app\build\outputs\apk\debug\app-debug.apk"
$DistDir = Join-Path $RustRigDir "dist"
New-Item -ItemType Directory -Force -Path $DistDir | Out-Null
$ApkDst = Join-Path $DistDir "CleanRoom-Guitar-Rig-android.apk"
Copy-Item -Force $ApkSrc $ApkDst
Write-Output "SUCCESS! Ready to install APK: $ApkDst ($([math]::Round((Get-Item $ApkDst).Length/1MB, 2)) MB)"
