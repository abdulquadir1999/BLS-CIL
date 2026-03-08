function Final_weights = calculate_weights(data, k, alpha)
    epsilon = 0.000001;
    % disp(data);
    % [k_1,k_2] = size(data);
    % fprintf("size of data %d , %d end \n",k_1,k_2);
    % Inputs:
    % data - Vector of samples (e.g., [70, 75, 80, 85, 90, 95, 100, 150])
    % k - Number of neighbors for KNN
    % alpha - Weight reduction factor for outliers
    n = size(data, 1); %% change to length to this function
    xh = size(data);
    % weights = zeros(n, 1);
    % Step 1: Calculate distances and identify neighbors
    distances = pdist2(data, data); % Pairwise distances

    %[k_1,k_2] = size(distances);
    %fprintf("size of distances %d , %d end \n",k_1,k_2);
    %fprintf("pairwise distance is %d",distances);
    [~, neighbor_indices] = sort(distances, 2); % Sort to find nearest neighbors

    % [k_1,k_2] = size(neighbor_indices);
    % fprintf("size neighbor_indices %d , %d end \n",k_1,k_2);
    % disp(neighbor_indices);
    neighbor_indices = neighbor_indices(:, 2:k+1); % Exclude self
    % Step 2: Calculate weights for each sample
    h = 1.0;
    [P, mu, Sigma] = func_gaussian_probability(data);

    P = P/sum(P);

    Q=zeros(length(data),1);
    is_outlier = false(n, 1);  % Logical array to store outlier status for each sample



    for i = 1:n

    x_i=data(i,:);    
    neighborhood = data(neighbor_indices(i, :)',:);

    % [k_1,k_2] = size(neighborhood);
    % fprintf("size of neighborhood %d , %d end \n",k_1,k_2);
    % Step 3: Estimate local density Q_i using KDE
    % [f, xi] = ksdensity(neighborhood);
    % Q_i = interp1(xi, f, data(i), 'linear', 'extrap'); % Local density at sample i

    % Gaussian kernel function for the 4 nearest neighbors of x_i
    Q_i = 0;
    for j = 1:k
        diff = (x_i - neighborhood(j, :)) / h;
        kernel_value = exp(-0.5 * sum(diff.^2)) / sqrt(2 * pi);  % Gaussian kernel
        Q_i = Q_i + kernel_value;
    end
    
    % Final KDE estimate for the local density
    Q_i = Q_i / (h * k);

    Q(i)=Q_i;

    % Step 4: Calculate distance from the mean of the neighborhood
    neighborhood_mean = mean(neighborhood);

    % [k_1,k_2] = size(neighborhood_mean);
    % fprintf("size of neighborhoodmean  %d , %d end \n",k_1,k_2);
    distance_i = norm(x_i - neighborhood_mean);
    

    % [k_1,k_2] = size(data_std);
    % fprintf("size of datastd %d , %d end \n",k_1,k_2);
    % disp(['The standard deviation of the data is: ', num2str(data_std)]);
    % Step 5: Define threshold for outlier detection
    % threshold = std(neighborhood);
    threshold = norm(std(neighborhood), 2);  % L2 norm of the standard deviation vector
    is_outlier(i) = distance_i > threshold;  % Store outlier status for current i
    % e = exp(1);
    % Step 6: Define P as a Gaussian centered at the sample
    % P = (1 / (sqrt(2 * pi) * std(data))) * exp(-0.5 * ((data - data(i)) / std(data)).^2);
    % P_2 = sqrt(2*pi)*data_std;
    % disp("print the P_2 is");
    % disp(P_2);

    % overall_mean = mean(data);
    % data_std = std(data) + epsilon;

    % P_1 = ((sqrt(2*pi)).*data_std);
    % % disp("print the P_1 is");
    % % disp(P_1);
    % % [k_1,k_2] = size(P_1);
    % % fprintf("size of P_1 is end %d , %d end \n",k_1,k_2);
    % P_2 = -((data - overall_mean).^2)./(2*(data_std.^2));
    % % disp("print the P_2 is \n");
    % % disp(P_2);
    % % P_2 = (-0.5).*P_2;
    % % disp("print the new P_2 is \n");
    % % disp(P_2);
    % % e = exp(1);
    % P_3 = exp(P_2);
    % % disp("print the P_3 is \n");
    % % disp(P_3);
    % % [k_1,k_2] = size(P_3);
    % % fprintf("size of P_3 is end %d , %d end \n",k_1,k_2);
    % 
    % P = P_1 *P_3'; %% doubt that i multiply in a revrse order
    % [k_1,k_2] = size(P);
    % fprintf("size of P is end %d , %d end \n",k_1,k_2);

    end
    Q=Q/sum(Q);

    D_KL = zeros(n,1);
    for i = 1:n
    % Step 7: Compute modified KL divergence
    D_KL(i) = sum(Q .* log(Q / P(i)));

    if is_outlier(i)
       D_KL(i) = alpha * D_KL(i); % Reduce impact of outliers
    end
    % Step 8: Calculate weight
    % weights(i) = exp(-D_KL);
    end
    weights = exp(-D_KL);
    Final_weights = weights / sum(weights);
end