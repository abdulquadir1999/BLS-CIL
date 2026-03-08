function S_neg = negative_weight(A,k,alpha)
    B1=A(A(:,end)~=1,1:end-1);
    S_neg = calculate_weights(B1,k,alpha);
end
