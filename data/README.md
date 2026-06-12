# Dataset

This project uses the **German Traffic Sign Recognition Benchmark (GTSRB)**, a
public image-classification dataset.

- Official site: https://benchmark.ini.rub.de/gtsrb_news.html
- Common mirror: https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign

No images are committed to this repository.

## Expected layout

Arrange images in one folder per class (any class names work; they are read in
sorted order):

```
data/
    class1/
        000.png
        001.png
        ...
    class2/
        ...
```

## Quick subset (optional)

The model defaults are sized for a small binary subset (two sign classes), which
is fast to train on CPU. To reproduce that setup, copy two class folders from the
full GTSRB training set into `data/class1` and `data/class2`. To train on more
classes, just add more folders — the number of output units adjusts automatically.
