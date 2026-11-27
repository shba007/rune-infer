@echo off
setlocal
call "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
if errorlevel 1 exit /b 1
set "PATH=C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja;C:\Program Files\CMake\bin;%PATH%"
cmake -S D:\Projects\Temp\llama-cpp-b12780 -B D:\Projects\Temp\llama-cpp-b12780\build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120 -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=ON -DLLAMA_CURL=OFF
if errorlevel 1 exit /b 1
cmake --build D:\Projects\Temp\llama-cpp-b12780\build --target llama-server -j 8
if errorlevel 1 exit /b 1
if not exist "%~dp0..\..\..\bin\llama-decision" mkdir "%~dp0..\..\..\bin\llama-decision"
copy /Y "D:\Projects\Temp\llama-cpp-b12780\build\bin\*.exe" "%~dp0..\..\..\bin\llama-decision\" >nul
copy /Y "D:\Projects\Temp\llama-cpp-b12780\build\bin\*.dll" "%~dp0..\..\..\bin\llama-decision\" >nul
for %%D in (cublas64_13.dll cublasLt64_13.dll cudart64_13.dll libomp.dll) do (
    if exist "%~dp0..\..\..\bin\llama-upstream\%%D" copy /Y "%~dp0..\..\..\bin\llama-upstream\%%D" "%~dp0..\..\..\bin\llama-decision\" >nul
)
