%Classification using Naive Bayes classifier
%Reading apple images
A1=imread('apple_04.jpg');
A2=imread('apple_05.jpg');
A3=imread('apple_06.jpg');
A4=imread('apple_07.jpg');
A5=imread('apple_11.jpg');
A6=imread('apple_12.jpg');
A7=imread('apple_13.jpg');
A8=imread('apple_17.jpg');
A9=imread('apple_19.jpg');
%Reading pears images
P1=imread('pear_01.jpg');
P2=imread('pear_02.jpg');
P3=imread('pear_03.jpg');
P4=imread('pear_09.jpg');
%Calculate for each image, colour and roundness
%For Apples
%1st apple image(A1)
hsv_value_A1=spalva_color(A1); %color
metric_A1=apvalumas_roundness(A1); %roundness
%2nd apple image(A2)
hsv_value_A2=spalva_color(A2); %color
metric_A2=apvalumas_roundness(A2); %roundness
%3rd apple image(A3)
hsv_value_A3=spalva_color(A3); %color
metric_A3=apvalumas_roundness(A3); %roundness
%4th apple image(A4)
hsv_value_A4=spalva_color(A4); %color
metric_A4=apvalumas_roundness(A4); %roundness
%5th apple image(A5)
hsv_value_A5=spalva_color(A5); %color
metric_A5=apvalumas_roundness(A5); %roundness
%6th apple image(A6)
hsv_value_A6=spalva_color(A6); %color
metric_A6=apvalumas_roundness(A6); %roundness
%7th apple image(A7)
hsv_value_A7=spalva_color(A7); %color
metric_A7=apvalumas_roundness(A7); %roundness
%8th apple image(A8)
hsv_value_A8=spalva_color(A8); %color
metric_A8=apvalumas_roundness(A8); %roundness
%9th apple image(A9)
hsv_value_A9=spalva_color(A9); %color
metric_A9=apvalumas_roundness(A9); %roundness
%For Pears
%1st pear image(P1)
hsv_value_P1=spalva_color(P1); %color
metric_P1=apvalumas_roundness(P1); %roundness
%2nd pear image(P2)
hsv_value_P2=spalva_color(P2); %color
metric_P2=apvalumas_roundness(P2); %roundness
%3rd pear image(P3)
hsv_value_P3=spalva_color(P3); %color
metric_P3=apvalumas_roundness(P3); %roundness
%4th pear image(P4)
hsv_value_P4=spalva_color(P4); %color
metric_P4=apvalumas_roundness(P4); %roundness
%selecting features(color, roundness, 3 apples and 2 pears)
%A1,A2,A3,P1,P2
%building matrix 2x5

%%--- Single perceptron
x1=[hsv_value_A1 hsv_value_A2 hsv_value_A3 hsv_value_P1 hsv_value_P2];
x2=[metric_A1 metric_A2 metric_A3 metric_P1 metric_P2];
% disp(x1)
% disp(x2)
P=[x1;x2];
%disp(P)
%Desired output vector
T=[1;1;1;-1;-1];

%{
% generate random initial values of w1, w2 and b
w1 = randn(1);
w2 = randn(1);
b = randn(1);
LR = 0.3;
e = inf;
while e ~= 0
    e = 0;
    for i = 1:5
        v = w1 * P(1,i) + w2 * P(2,i) + b;
        if v > 0
            y = 1;
        else
            y = -1;
        end
        err = T(i) - y;
        w1 = w1 + LR * err * P(1,i);
        w2 = w2 + LR * err * P(2,i);
        b = b + LR * err;
        e = e + abs(err);
    end
end
disp('Final weights:');
disp(w1);
disp(w2);
disp('Final bias:');
disp(b);
disp('Final total error:');
disp(e);

for i = 1:8
    v = w1 * Test(1,i) + w2 * Test(2,i) + b;
    if v > 0
        fprintf('Image %d: Apple\n', i);
    else
        fprintf('Image %d: Pear\n', i);
    end
end
%}


%%------Naive Bayes------

%Training data: 3 apples (A1,A2,A3) and 2 pears (P1,P2)
x1=[hsv_value_A1 hsv_value_A2 hsv_value_A3 hsv_value_P1 hsv_value_P4];   % colour
x2=[metric_A1 metric_A2 metric_A3 metric_P1 metric_P4];                  % roundness
P=[x1;x2];                       % 2 x 5 (rows = features, columns = images)
%Desired output: 1 = apple, -1 = pear
T=[1;1;1;-1;-1];

%Naive Bayes training
X = P';                          % 5 x 2: one row per image (colour, roundness)
labels = T;
% Gaussian Naive Bayes: learns mean, std and prior for each class.
% 'Prior','uniform' = apples and pears are equally likely (remove it to use 3/5 and 2/5)
model = fitcnb(X, labels);

%Test data: apples A4..A9 and pears P3, P4
y1 = [hsv_value_A4 hsv_value_A5 hsv_value_A6 hsv_value_A7 hsv_value_A8 hsv_value_A9 hsv_value_P3 hsv_value_P2];
y2 = [metric_A4 metric_A5 metric_A6 metric_A7 metric_A8 metric_A9 metric_P3 metric_P2];
Test = [y1; y2];                 % 2 x 8

%Classification of the test images
pred = predict(model, Test');    % Test' is 8 x 2: one row per image


for i = 1:8
    if pred(i) == 1
        fprintf('Image %d: Apple\n', i);
    else
        fprintf('Image %d: Pear\n', i);
    end
end
