@echo off
setlocal
call "%ProgramFiles(x86)%\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
cl /nologo /std:c++17 /EHsc /O2 /MD /LD "%~dp0placement.cpp" /Fo"%~dp0runs\placement.obj" /link /OUT:"%~dp0placement.dll" /IMPLIB:"%~dp0runs\placement.lib"
exit /b %errorlevel%
