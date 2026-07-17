@echo off
"%~dp0..\OpenFace_2.2.0_win_x64\FeatureExtraction.exe" -f "%~dp0..\data\daisee_sample\4100292088.avi" -out_dir "%~dp0..\output" -2Dfp -pose -gaze -aus -no3Dfp -noMug -noGazeAngle -noPDM -vis
pause
