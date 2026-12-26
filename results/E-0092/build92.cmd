@echo off
setlocal
call "%ProgramFiles(x86)%\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
cl /nologo /std:c++17 /EHsc /O2 /MD /LD "%~dp0paths92.cpp" /Fo"%~dp0paths92.obj" /link /OUT:"%~dp0paths92.dll" /IMPLIB:"%~dp0paths92.lib"
exit /b %errorlevel%
