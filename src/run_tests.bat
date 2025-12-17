@echo off
setlocal

set datasets=ecoli.txt glass.txt ionosphere.txt iris_bezdek.txt landsat.txt letter_recognition.txt segmentation.txt vehicle.txt wine.txt yeast.txt
set maxIterations=100
set convergenceThresh=0.000001
set numRuns=1

for %%d in (%datasets%) do (
    echo Processing dataset: %%d
    for /L %%n in (2, 1, 10) do (
        java test phase1_data_sets\%%d %%n %maxIterations% %convergenceThresh% %numRuns%
    )
)

pause
endlocal