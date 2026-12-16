function features = extract_letter_features(file_name, num_rows)
%%  features = pozymiai_raidems_atpazinti(file_name, num_rows)
% Features = pozymiai_raidems_atpazinti(image_file_name, Number_of_symbols_lines)
% example of function use:
% Feaures = pozymiai_raidems_atpazinti('test_data.png', 8);
%%
% Read image with written symbols
img = imread(file_name);
figure(12), imshow(img)
%% Perform segmentation of the symbols and write into cell variable 
% RGB image is converted to grayscale
img_gray = im2gray(img);
% a threshold value is calculated for binary image conversion
threshold = graythresh(img_gray);
% a grayscale image is converte to binary image
img_binary = im2bw(img_gray,threshold);
% show the resulting image
figure(1), imshow(img_binary)
% search for the contour of each object
img_edges = edge(uint8(img_binary));
% show the resulting image
figure(2),imshow(img_edges)
% fill the contours
se = strel('square',25); % structuring element for filling
img_dilated = imdilate(img_edges, se); 
% show the result
figure(3),imshow(img_dilated)
% fill the holes
img_filled= imfill(img_dilated,'holes');
% remove objects touching the image border (shadow edges, paper edges)
%img_filled = imclearborder(img_filled);
% remove small blobs (noise) and huge blobs (shadows)
img_filled = bwareaopen(img_filled, 2000);
%img_filled = img_filled & ~bwareaopen(img_filled, 150000);
% remove blobs much smaller than the biggest remaining one (leftover noise)
% areas_tmp = regionprops(bwlabel(img_filled), 'Area');
% if ~isempty(areas_tmp)
%     areas_tmp = [areas_tmp.Area];
%     keep_tmp = find(areas_tmp >= 0.2*max(areas_tmp));
%     img_filled = ismember(bwlabel(img_filled), keep_tmp);
% end
% show the result
figure(4),imshow(img_filled)
% set labels to binary image objects
[labeled num_objects] = bwlabel(img_filled);
%disp(num_objects)
% calculate features for each symbol
obj_props = regionprops(labeled);
% find/read the bounding box of the symbol
obj_bounds = [obj_props.BoundingBox];
% change the sequence of values, describing the bounding box
obj_bounds = reshape(obj_bounds,[4 num_objects]); % num_objects - number of objects
% reag the mass center coordinate
obj_centers = [obj_props.Centroid];
% group center coordinate values
obj_centers = reshape(obj_centers,[2 num_objects]);
obj_centers = obj_centers';
% set the label/number for each object in the image
obj_centers(:,3) = 1:num_objects;
% arrange objects according to the column number
obj_centers = sortrows(obj_centers,2);
% sort accordign to the number of rows and number of symbols in the row
num_letters = num_objects/num_rows;
for k = 1:num_rows
    obj_centers((k-1)*num_letters+1:k*num_letters,:) = ...
        sortrows(obj_centers((k-1)*num_letters+1:k*num_letters,:),3);
end
% cut the symbol from initial image according to the bounding box estimated in binary image
for k = 1:num_objects
    objects{k} = imcrop(img_binary,obj_bounds(:,obj_centers(k,3)));
end
% show one of the symbol's image
figure(5),
for k = 1:num_objects
   subplot(num_rows,num_letters,k), imshow(objects{k})
end
% image segments are cutt off
for k = 1:num_objects % num_objects = 88, if there are 88 letters
    fragment = objects{k};
    % estimate the size of each segment
    [height, width] = size(fragment);
    
    % eliminate white spaces
    % calculate the sum of each column
    column_sums = sum(fragment,1);
    % delete the columns whose sum equals the height
    fragment(:,column_sums == height) = [];
    % recalculate the object size
    [height, width] = size(fragment);
    % 2. Eliminate white rows
    % calculate the sum of each row
    row_sums = sum(fragment,2);
    % delete the rows whose sum equals the width
    fragment(row_sums == width,:) = [];
    objects{k}=fragment;% write in place of the uncropped one
end
% show the segment
figure(6),
for k = 1:num_objects
   subplot(num_rows,num_letters,k), imshow(objects{k})
end
%%
%% Make all segments of the same size 70x50
for k=1:num_objects
    fragment=objects{k};
    fragment_7050=imresize(fragment,[70,50]);
    % divide each image into 10x10 size segments
    for m=1:7
        for n=1:5
            % calculate an average intensity for each 10x10 segment
            row_brightness=sum(fragment_7050((m*10-9:m*10),(n*10-9:n*10)));
            brightness((m-1)*5+n)=sum(row_brightness);
        end
    end
    % the maximum possible brightness value in a 10x10 segment is 100
    % normalize the brightness values to the interval [0, 1]
    % perform normalization
    brightness = ((100-brightness)/100);
    % transform features into column-vector
    brightness = brightness(:);
    % save all fratures into single variable
    features{k} = brightness;
end