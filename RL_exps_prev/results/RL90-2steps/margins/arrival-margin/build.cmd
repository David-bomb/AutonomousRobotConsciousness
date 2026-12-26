@echo off
setlocal
call "%ProgramFiles(x86)%\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
pushd "%~dp0"
if not exist build mkdir build
set "MARGIN_TARGETS=margin_teacher margin_view"
if "%~1"=="teacher" set "MARGIN_TARGETS=margin_teacher"
for %%n in (%MARGIN_TARGETS%) do (
  cl /nologo /O2 /EHsc /std:c++17 /LD /MD /Brepro /Fo"build\%%n.obj" "%%n.cpp" /link /Brepro /OUT:"%%n.dll" /IMPLIB:"build\%%n.lib"
  if errorlevel 1 exit /b 1
)
popd
