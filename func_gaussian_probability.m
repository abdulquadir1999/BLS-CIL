function [P, mu, Sigma] = func_gaussian_probability(X)
    % X: Data matrix (n x d), where each row is a data sample x_i
    
    [n, d] = size(X);  % n: number of samples, d: dimensionality

    % Compute the mean vector (1 x d)
    mu = mean(X, 1);  % Mean across each column (feature)
    
    % Compute the covariance matrix (d x d)
    Sigma = cov(X);   % MATLAB's cov function computes covariance matrix

    % Center the data by subtracting the mean
    X_centered = X - mu;

    % Compute the determinant and inverse of the covariance matrix
    Sigma_inv = inv(Sigma);
    Sigma_det = det(Sigma);

    % Calculate the normalization constant (1 / (2 * pi)^(d / 2) * |Sigma|^(1/2))
    norm_const = 1 / ((2 * pi)^(d / 2) * sqrt(Sigma_det));

    % Calculate the exponent term for each sample
    exponent = -0.5 * sum((X_centered * Sigma_inv) .* X_centered, 2);

    % Compute the Gaussian probability for each sample
    P = norm_const * exp(exponent);
end
