@echo off
setlocal
call "%ProgramFiles(x86)%\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
pushd "%~dp0"
if "%1"=="sign" goto sign
if "%1"=="feasible" goto feasible
cl /nologo /O2 /MT /EHsc /std:c++17 /LD routes.cpp /link /out:routes.dll
if errorlevel 1 exit /b 1
:sign
cl /nologo /O2 /MT /EHsc /std:c++17 /LD route_sign.cpp /link /out:route_sign.dll
if errorlevel 1 exit /b 1
:feasible
cl /nologo /O2 /MT /EHsc /std:c++17 /LD feasible.cpp /link /out:feasible.dll
set "code=%errorlevel%"
popd
exit /b %code%
