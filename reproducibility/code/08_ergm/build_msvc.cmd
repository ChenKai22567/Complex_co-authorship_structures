@echo off
setlocal
set "VSCMD_SKIP_SENDTELEMETRY=1"
rem Only called inside the private rerun build directory. No registry changes.
set "vswhere=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%vswhere%" goto existing
rem Prefer the toolset used for the published chains when installed.
for /f "usebackq tokens=*" %%i in (`"%vswhere%" -products * -property installationPath`) do if exist "%%i\VC\Tools\MSVC\14.39.33519\bin\Hostx64\x64\cl.exe" set "paper_vs=%%i"
if not defined paper_vs goto other
call "%paper_vs%\Common7\Tools\VsDevCmd.bat" -arch=x64 -host_arch=x64 -vcvars_ver=14.39 -no_logo
if not errorlevel 1 goto compile
:other
for /f "usebackq tokens=*" %%i in (`"%vswhere%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "vsroot=%%i"
if not defined vsroot goto existing
call "%vsroot%\Common7\Tools\VsDevCmd.bat" -arch=x64 -host_arch=x64 -no_logo
:existing
where cl.exe
if errorlevel 1 exit /b 2
:compile
where cl.exe
cl.exe /Brepro /nologo /EHsc /std:c++17 /utf-8 /O2 /MT /LD tail.cpp /link /Brepro /OUT:tail.dll
exit /b %errorlevel%
