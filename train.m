function [train_accuracy,Model,train_time] = train(dataTrain,option)
train_x=dataTrain(:,1:end-1);
trainY=dataTrain(:,end);

dataY_train=trainY;

U_dataY_train = [0,1];
nclass=2; 
dataY_train_temp = zeros(numel(dataY_train),nclass); 

for i=1:nclass %loop runs column wise
    idx = dataY_train==U_dataY_train(i);
    dataY_train_temp(idx,i)=1;
end
N1=option.n1;
N2=option.n2;
N3=option.n3;
N4=1;
C=option.c;
alpha = 0.1;
k=4;
tic
H1 = [train_x .1 * ones(size(train_x,1),1)];
Z=[];
for i=1:N2
    we=2*rand(size(train_x,2)+1,N1)-1;
    We{i}=we;
    A1 = H1 * we;
    A1 = mapminmax(A1);
    Z=[Z,A1];
    clear we;
    clear A1;
end


%%%%%%%%%%%%%%%%%%%%%%%%%%%%Trimming the feature layer%%%%%%%%%%%%%%%%%%%%%%
Z_trim= applyTrimmedMean(Z,alpha);


%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%Enhancement Layer%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

for i=1:N4 %This loop is not taken in the original code, they just took only one window in the enhancement layer
H2 = [Z_trim .1 * ones(size(trainY,1),1)];
if N1*N2>=N3
     wh=orth(2*rand(N2*N1+1,N3)-1);
else
    wh=orth(2*rand(N2*N1+1,N3)'-1)'; 
end
Wh{i}=wh;
H=[];
   
    A2 = H2 * wh;
    A2=tansig(A2);
    H=[H,A2];
    clear wh;
    clear A2;
end

%%%%%%%%%%%%%%%% Trimming the enhancement layer %%%%%%%%%%%%%%%%
H_trim = applyTrimmedMean(H,alpha);

A_trim=[Z_trim,H_trim];

%%%%%%%%% Trying to applying RVFL %%%%%%%%%%%%%%%%
dataTrain = [A_trim,trainY];
A1 = dataTrain(trainY==1,:);
B1 = dataTrain(trainY~=1,:);
A1 = A1(:, 1:end-1);
B1 = B1(:, 1:end-1);   
m1=size(A1,1); 
m2=size(B1,1);

%[Sp,Sn]=IF_non_linear_score_values(A,option.mu);
Sp = positive_weight(dataTrain,k,alpha);
Sn = negative_weight(dataTrain,k,alpha);

if strcmp(option.method,'Class_Spec')
    D1=m2/(m1+m2);
    D2=m1/(m1+m2);
else
    D1=1;
    D2=m1/m2;
end
lp=C*D1; ln=C*D2;
% size(A)
Sp = diag(Sp);
Sn = diag(Sn);
trainY_pos=[ones(size(A1,1),1),zeros(size(A1,1),1)];
% trainY_neg = (-1*ones(size(B1,1),1));
trainY_neg=[zeros(size(B1,1),1),ones(size(B1,1),1)];

Iden = eye(size(A1,2));

W = inv(((1/lp)+(1/ln))*Iden + (1+(lp/ln))*(A1'*Sp)*A1 + (1+(ln/lp))*(B1'*Sn)*B1)*((1+(lp/ln))*(A1'*Sp)*(trainY_pos) + (1+(ln/lp))*(B1'*Sn)*(trainY_neg));

Model.W=W;
Model.Wh=Wh;
Model.We=We;
trainY_temp=A_trim*W; %trainY_temp=dataTrain*W;

train_time=toc;

%%%%%%%%%%%%%%%%% TRAINING ACCURACY FOR CLASSIFICATION PROBLEM

trainY_temp1 = bsxfun(@minus,trainY_temp,max(trainY_temp,[],2)); %for numerical stability
num = exp(trainY_temp1);
dem = sum(num,2);
prob_scores = bsxfun(@rdivide,num,dem);
[~,indx] = max(prob_scores,[],2);
[~, ind_corrClass] = max(dataY_train_temp,[],2);
train_accuracy = mean(indx == ind_corrClass)*100;
end