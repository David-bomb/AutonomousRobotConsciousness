@echo off
setlocal
if not defined LAB_ROOT set "LAB_ROOT=C:\Users\David\pers_projects\Codex_research_lab"
call "C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
pushd "%~dp0"
cl /nologo /O2 /EHsc /std:c++17 /LD /I"%~dp0shared-native" prefixes.cpp /link /OUT:prefixes.dll
set rc=%errorlevel%
popd
exit /b %rc%
