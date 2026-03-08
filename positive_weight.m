function S_pos = positive_weight(A,k,alpha)
    A1=A(A(:,end)==1,1:end-1);
    S_pos = calculate_weights(A1,k,alpha);
end