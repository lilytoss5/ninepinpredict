# ninepinpredict
## NINEPIN BOWLING PREDICTION
### Authors: Liilia Tõnisson

#### Motivations: 
The main motivation for this project was the fact that I personally am a ninepin bowling player and even if I would not get anything relevant out of this project, it would still at least be a fun ride to do something related to your beloved hobby. In terms of "business goals", I am hoping to use the model to make better decisions about which opponents to select in club games and later even guess, who should belong to the national team.

The premise of this project is very simple - given an input of player name, amount of throws, gender, date and location, the model will try to predict the player's score. We will also try to analyse the base data a bit, to maybe find some interesting information about results in the past.

If anyone would like to repeat the analysis, it is pretty simple, you should just clone the repository (using git clone), the file all_bowling_performances.csv should contain all the necessary data, combined from single tournaments and club matches starting in the year 2000 up to 2026 and club games starting from the year 2020 to 2026.
The necessary resources for simply analyzing the cleaned data can be found in the folder "Base_data_analysis" (it might be necessary to edit some scripts to rename file locations, because they might have become a bit messed up due to folder restructuring).

The resources for training the random forest regression model, that was tested, and the CatBoost regression model, that ended up getting used in the end thanks to achieving the best MAE on the validation dataset, can be found in the "training" folder.

The testing folder contains files related to actually testing the final model, it's results and the baseline calculation file for comparison.

In the project root, you can also find the file "predictor.py", which can be used to create a prediction for a future match, insert a match result after it has happened and evaluate real world performance based on that.
