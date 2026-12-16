
%% LW3 - Radial Basis Function Network (RBF)
clc
clear all
close all

%% 1. Generate training data

x = 0.1:1/22:1;

% Desired output
d = ((1 + 0.6 * sin(2 * pi * x / 0.7)) + 0.3 * sin(2 * pi * x)) / 2;

plot(x, d, 'b-x')
hold on
grid on

%% 2. Hidden layer initialization

% C and R of RBF 1
c1 = 0.19;
r1 = 0.2;
% C and R of RBF 2
c2 = 0.91;
r2 = 0.2;
% C and R of RBF 3
% c3 = 1.53;
% r3 = 0.17;

%% 3. Output layer initialization

w1 = rand(1);
w2 = rand(1);
% w3 = rand(1);
w0 = rand(1);

eta = 0.1;

%% 4. Training using perceptron learning algorithm

for j = 1:100

    for i = 1:length(x)

        % Gaussian RBF 1
        F1 = exp(-((x(i) - c1)^2) / (2 * r1^2));

        % Gaussian RBF 2
        F2 = exp(-((x(i) - c2)^2) / (2 * r2^2));

        % Gaussian RBF 3
        % F3 = exp(-((x(i) - c3)^2) / (2 * r3^2));

        % Output layer
        % y = w1 * F1 + w2 * F2 + w3 * F3 + w0;
        y = w1 * F1 + w2 * F2 + w0;

        % Calculate error
        e = d(i) - y;

        % Update output layer weights
        w1 = w1 + eta * e * F1;
        w2 = w2 + eta * e * F2;
        % w3 = w3 + eta * e * F3;
        w0 = w0 + eta * e;

    end

end

%% 5. Display trained parameters

disp('Trained output layer parameters:')
disp(['w1 = ', num2str(w1)])
disp(['w2 = ', num2str(w2)])
% disp(['w3 = ', num2str(w3)])
disp(['w0 = ', num2str(w0)])

%% 6. Testing the trained RBF network

x1 = 0.1:1/75:1;

y_new = zeros(size(x1));

for i = 1:length(x1)

    % Gaussian RBF 1
    F1 = exp(-((x1(i) - c1)^2) / (2 * r1^2));

    % Gaussian RBF 2
    F2 = exp(-((x1(i) - c2)^2) / (2 * r2^2));

    % Gaussian RBF 3
    % F3 = exp(-((x1(i) - c3)^2) / (2 * r3^2));

    % Output layer
    % y_new(i) = w1 * F1 + w2 * F2 + w3 * F3 + w0;
    y_new(i) = w1 * F1 + w2 * F2 + w0;

end

%% 7. Plot approximation

plot(x1, y_new, 'r-o')
hold off