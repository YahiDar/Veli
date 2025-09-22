# Veli: Unsupervised Method and Unified Benchmark for Low-Cost Air Quality Sensor Correction

Access the dataset repository through the [Air Quality Sensor Data Repository (AQ-SDR) Here](https://github.com/YahiDar/AQ-SDR)

## Basic information:

Make sure to download the dataset and run the instructions. The shell script in the AQ-SDR repository creates the dataset in the format required for this repository.

For the training and testing scripts, make sure to specify the required directory (`train_veli.py` requires the EU data directory, `fine_tune_taiwan.py` requires the taiwanese out of distribution data. `test_veli.py` works on either of them).

The `requirements.txt` file has all the libraries required to run this model. We also provide the packages through a toml file (poetry) for your convenience.

The dataset is large in size, but the model is lightweight, so you can make it run as long as you have at least 500MB of VRAM.

If you are going to use either this work on the AQ-SDR dataset, please make sure to cite

```

```

## Details

