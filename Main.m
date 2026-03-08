clear;
clc;
warning('off', 'all');

Directory=dir('.\*.csv');
l=length(Directory);

for u=1:l
    t1=strcat('.\',Directory(u).name);

    All_data=importdata(t1);

    [m,n]=size(All_data);
    for i=1:m
        if All_data(i,n)==-1
            All_data(i,n)=0;
        end
    end

    All_X_data=zscore((All_data(:,1:end-1))')';
    All_Y_data=All_data(:,end);
    All_data=[All_X_data,All_Y_data];

    rng("default");
    cv = cvpartition(size(All_data,1),'HoldOut',0.3);
    idx = cv.test;
    % Separate to training and test data
    train_data = All_data(~idx,:);
    test_data  = All_data(idx,:);

    option.c=10;
    option.n1 = 10;
    option.n2 = 5;
    option.n3=5;
    option.method='Algo1';
    Opt_para.kerfPara.pars=0.125;
    option.mu=Opt_para.kerfPara.pars;
    %testing and training
    [train_accuracy,validation_accuracy,train_time,valid_time] = BLS_Classification(train_data,test_data,option);
end
