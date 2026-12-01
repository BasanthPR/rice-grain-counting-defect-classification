# Rice Grain Counting and Defect Classification

This 2022 computer vision assignment estimates how many rice grains are in a photo and how many appear broken. OpenCV finds candidate grains and a TensorFlow/Keras convolutional neural network (CNN) labels each crop as whole or broken.

## Image-to-count workflow

1. Read a grayscale source image. Apply adaptive mean thresholding and morphological erosion, then detect external contours. The notebook saves threshold, erosion, and contour images so the detection step can be inspected separately.
2. Crop each contour's bounding box from the processed image, center it on a 300 × 300 background, and resize it to 50 × 50 pixels.
3. Write labeled crops from the whole-grain and broken-grain source images into train and validation directories. The training generator rescales pixels and applies shear, zoom, and horizontal flips.
4. Train a binary CNN with two convolution and max-pooling blocks and a sigmoid output. On a mixed image, run contour detection and classify each crop, then count the two classes and calculate the broken-grain share.

## What the example shows

The saved mixed-image run produced **364 contours, 256 predicted whole grains, and 108 predicted broken grains**, for a predicted broken-grain share of **29.7%**. Those are model outputs. There is no annotated count for that image in the notebook. The saved training and validation curves also use crops from the same labeled source photographs, so performance on new photographs remains unmeasured.

Touching grains can merge into a single contour, and fragments can produce extra contours. A more informative evaluation would hold out entire photos, compare detected counts with manual counts, and score the classifier on individually labeled crops. That would show whether errors come from detection or classification.

## Training metrics

The CNN uses Adam and binary cross-entropy. At epoch 200 the saved run reports training loss of 0.3334 and accuracy of 86.87%, and validation loss of 0.4552 and accuracy of 87.50%. The notebook plots all four series. Crop-level accuracy and the mixed-image broken-grain share describe different tasks. The mixed-image inference cell also omits the rescaling applied by the training and validation generators, so those counts should be read as an example of the workflow.

## Inspect or rerun

Open the [Jupyter notebook](Basanth%20PR_Rice%20grain%20classification.ipynb) to see the preprocessing and saved inference run. The repository includes [whole-grain](full_grain_4.jpg), [broken-grain](broken_grain_1.jpg), and [mixed-grain](mixed_grain_1.jpg) sample photos. The notebook uses NumPy, OpenCV, Matplotlib, and TensorFlow/Keras. When running it locally, point the image variables at the root-level photos, create the output directories before writing crops, and start with a clean `mixed/` directory for each photo.

The original notebook uses legacy Keras module paths and `predict_classes`. Use a compatible historical environment for an unchanged rerun. A current Keras adaptation also needs to use the same pixel scaling at prediction time as it uses during training.
