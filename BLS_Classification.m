function [train_accuracy,validation_accuracy,train_time,valid_time] = BLS_Classification(dataTrain,dataTest,option)

% Train RVFL
[train_accuracy,Model,train_time] = train(dataTrain,option);

% Using trained model, predict the testing data
[validation_accuracy,valid_time] = validation(dataTest,option,Model);

end
%EOF