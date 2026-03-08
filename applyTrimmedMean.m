function z_trimmed = applyTrimmedMean(z, alpha)
    % z is an m-by-n matrix (m samples, n features)
    % alpha is the trimming proportion (e.g., 0.1 for 10%)
    % z_trimmed is the matrix after applying the trimmed mean transformation
    [m, n] = size(z); % Get the number of samples (m) and features (n)
    z_trimmed = zeros(size(z)); % Initialize the output matrix
    % Loop over each feature (column)
    for j = 1:n
    z_j_sorted = sort(z(:, j)); % Sort the feature values
    trim_count = floor(alpha * m); % Number of values to trim
    % Calculate the trimmed mean
    trimmed_mean = mean(z_j_sorted(trim_count+1:end-trim_count));
    % Subtract the trimmed mean from the original values
    z_trimmed(:, j) = z(:, j) - trimmed_mean;
    end
end