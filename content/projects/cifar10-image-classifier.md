+++
title = 'CIFAR-10 Image Classifier'
date = '2026-04-27'
draft = false
topic = 'Machine Learning'
tags = ['deep-learning', 'cnn', 'tensorflow', 'computer-vision', 'streamlit']
summary = 'A compact CNN for the 10 CIFAR-10 classes with a Streamlit upload app; about 72% test accuracy.'
role = ''
team = 1
github = 'https://github.com/imello17/simple-image-classifier'
website = ''
link = ''
+++

## Overview

An end-to-end image classifier: a convolutional neural network trained on CIFAR-10's 50,000 training images
(10 classes, from airplanes to trucks), and a Streamlit web app where you upload any photo and get a prediction.
The goal was a complete small system rather than a leaderboard score: train a model, evaluate it per class to see
where it fails, and put it behind an interface that a non-technical user can try.

## What I did

- **Model.** A deliberately small CNN in TensorFlow/Keras: three convolution layers (32, 64, 64 filters) with
  max-pooling, a 64-unit dense layer and a 10-way output. That's 122,570 parameters in total.
- **Fighting overfitting.** I added dropout (0.5) before the output layer, and early stopping with patience 3
  that restores the best weights. Training ran 20 epochs and kept the weights from epoch 17.
- **Evaluation.** Accuracy, macro precision and recall, a per-class report and a confusion matrix on the 10,000
  test images, plus batch inference timing.
- **Web app.** A Streamlit app that resizes an uploaded photo to 32×32 and shows the predicted class, its
  confidence, and a timing breakdown (preprocessing, inference, total). I packaged it for cloud deployment with
  pinned Python and TensorFlow versions.

## Results

The model reaches **about 72% test accuracy** (72.5%; macro precision 72.7%). The test set was also used for early
stopping, so this figure is slightly optimistic.

{{< plot src="/images/projects/cifar10-image-classifier/training-curves.png"
    alt="Training and validation loss and accuracy over 20 epochs"
    caption="Loss and accuracy per epoch. The validation curve flattens around 0.72 while training accuracy keeps rising." >}}

The per-class picture is more interesting than the headline:

- **Vehicles are easy:** automobile (0.87 precision) and ship (0.84) score best.
- **Animals are hard:** cat (0.52) and bird (0.60) are the weakest classes. The single biggest error is dogs
  predicted as cats (215 of 1,000 dogs). At 32×32 pixels, many cats and dogs look alike.

{{< plot src="/images/projects/cifar10-image-classifier/confusion-matrix.png"
    alt="10 by 10 confusion matrix of true versus predicted CIFAR-10 labels"
    caption="Confusion matrix on the 10,000 test images. Most errors fall within the animal classes, cat↔dog above all." >}}

Batch inference averages **0.66 ms per image** on a CPU.

## What I'd do next

- Hold out a separate validation split for early stopping, so the test score is fully clean.
- Fix image-size handling in the web app so arbitrary uploads are processed reliably.
